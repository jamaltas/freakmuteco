mod bessel_functions_gsl;

mod interp_zero_alloc;

use bessel_functions_gsl::{bessel_i1_scaled_fast};
use interp_zero_alloc::{interp_zero_alloc, InterpMode};

use ndarray::{Array, Array1, Array2, Array3, Array4, Array5, Axis};
use rayon::prelude::*;
use std::error::Error;
use std::time::Instant;
use quadrature::integrate;
use fastapprox::faster;

// --- Data Structures for Organization ---
/// Holds all the fixed configuration parameters for the simulation.
struct AppConfig {
    taumin: f32,
    taumax: f32,
    g: f32,
    c: f32,
    lam: f32,
    nu: f32,
    tau_lam: f32,
    rd: f32,
    smin: f32,
    smax: f32,
    ds: f32,
    dtau: f32,
    xcmin: f32,
    xcmax: f32,
    dxc: f32,
    mmin: f32,
    mmax: f32,
    dm: f32,
    niter: usize,
}

/// Holds the computed grids for time and model parameters.
struct Grids {
    t: Array1<f32>,
    ss: Array1<f32>,
    taus: Array1<f32>,
    ms: Array1<f32>,
    xcs: Array1<f32>,
    tfine: Array1<f32>,
}

/// Holds pre-computed arrays that don't change during the main iteration.
struct PrecomputedData {
    logpriors: Array1<f32>,
    logpriortau: Array1<f32>,
    logpriorm: Array1<f32>,
    kap: f32,
}

/// Holds helper matrices that are re-calculated in each iteration of the main loop.
struct IterationData {
    ee: Array2<f32>,
    eeup: Array1<f32>,
    bkn: Array2<f32>,
    exps: Array4<f32>,
    expsne: Array2<f32>,
    rmu: Array5<f32>,
    rmune: Array3<f32>,
    ai: Array1<f32>,
    taxc: Vec<usize>,
}

// --- Setup and Initialization Functions ---

/// Creates and returns the application's configuration parameters.
fn setup_config() -> AppConfig {
    AppConfig {
        taumin: -20.0,
        taumax: 112.0,
        g: 8.0,
        c: 2.0,
        lam: 0.1,
        nu: 0.3,
        tau_lam: 50.0,
        rd: 1.0,
        smin: 0.01,
        smax: 0.25,
        ds: 0.01,
        dtau: 4.0,
        xcmin: 0.6,
        xcmax: 0.8,
        dxc: 0.1,
        mmin: 0.5,
        mmax: 2.0,
        dm: 0.5,
        niter: 4,
    }
}

/// Creates and returns the time and parameter grids based on the config.
fn setup_grids(config: &AppConfig) -> Grids {
    let t_values: Vec<f32> = (0..=config.taumax as i32)
        .step_by(config.g as usize)
        .map(|v| v as f32)
        .collect();
    let t = Array1::from_vec(t_values);

    let num_s_steps = ((config.smax - config.smin) / config.ds).round() as i32 + 1;
    let ss = Array1::from_shape_fn(num_s_steps as usize, |i| config.smin + i as f32 * config.ds);

    let num_tau_steps = ((config.taumax - config.taumin) / config.dtau).round() as i32 + 1;
    let taus = Array1::from_shape_fn(num_tau_steps as usize, |i| config.taumin + i as f32 * config.dtau);
    
    let num_m_steps = ((config.mmax - config.mmin) / config.dm).round() as i32 + 1;
    let ms = Array1::from_shape_fn(num_m_steps as usize, |i| config.mmin + i as f32 * config.dm);

    let num_xc_steps = ((config.xcmax - config.xcmin) / config.dxc).round() as i32 + 1;
    let xcs = Array1::from_shape_fn(num_xc_steps as usize, |i| config.xcmin + i as f32 * config.dxc);

    let tfine_values: Vec<f32> = (config.taumin as i32..=config.taumax as i32).map(|v| v as f32).collect();
    let tfine = Array1::from_vec(tfine_values);

    Grids { t, ss, taus, ms, xcs, tfine }
}

/// Pre-processes the raw read counts in-place and returns the total reads per time point.
fn preprocess_reads(reads: &mut Array2<f32>) -> Array1<f32> {
    let r: Array1<f32> = reads.sum_axis(Axis(0));
    reads.mapv_inplace(|x| if x < 1.0 { 1.0 } else { x });
    r
}

/// Pre-computes arrays that are constant throughout the iterations.
fn precompute_data(grids: &Grids, config: &AppConfig) -> PrecomputedData {
    let big_t = config.taumax - config.taumin;
    
    let logpriors = grids.ss.mapv(|s| -s / config.lam + (config.ds * config.dtau * s / (config.lam.powi(2) * big_t)).ln());

    let logpriorm = grids.ms.mapv(|m| -m / config.nu + (config.dm * config.dxc * m / (config.nu.powi(2) * (config.xcmax - config.xcmin))).ln());
    
    // This penalizes later establishment times. 
    let logpriortau = grids.taus.mapv(|tau| -tau / config.tau_lam);

    PrecomputedData { logpriors, logpriortau, logpriorm, kap: 2.5 }
}

/// Calculates the initial guess for the mean fitness `sbi` on the coarse grid `t`.
fn calculate_initial_sbi_coarse(reads: &Array2<f32>, grids: &Grids) -> Array1<f32> {
    let n_lin = reads.shape()[0];
    let km = grids.t.len();

    let first_col = reads.column(0);
    let last_col = reads.column(reads.ncols() - 1);
    let mean_first_col = first_col.mean().unwrap_or(0.0);

    let putneut_indices: Vec<usize> = (0..n_lin)
        .filter(|&i| first_col[i] < mean_first_col && first_col[i] > last_col[i] && last_col[i] > 1.0)
        .collect();

    let mut sbic = Array1::<f32>::zeros(km);
    if !putneut_indices.is_empty() {
        let putneut_reads = reads.select(Axis(0), &putneut_indices);
        for k in 1..km {
            let mut col_k_data = putneut_reads.column(k).to_vec();
            let mut col_k_minus_1_data = putneut_reads.column(k - 1).to_vec();
            let median_k = median(&mut col_k_data);
            let median_k_minus_1 = median(&mut col_k_minus_1_data);
            
            let s_val = if median_k > 0.0 && median_k_minus_1 > 0.0 {
                -(median_k / median_k_minus_1).ln() / (grids.t[k] - grids.t[k - 1])
            } else { 0.0 };
            sbic[k] = s_val.max(sbic[k - 1]);
        }
    }
    sbic
}

// --- Main Algorithm Functions ---

/// Updates the set of helper matrices based on the current mean fitness `sbi` and ancestor fraction `ancf`.
fn update_iteration_data(
    sbi: &Array1<f32>,
    ancf: &mut Array1<f32>,
    is_first_iter: bool,
    reads: &Array2<f32>,
    grids: &Grids,
    config: &AppConfig,
) -> IterationData {
    let interp_mode = InterpMode::Extrapolate;
    let km = grids.t.len();
    let ls = grids.ss.len();
    let ltau = grids.taus.len();
    let lxc = grids.xcs.len();
    let lm = grids.ms.len();

    /*
    // Calculate ci from sbi
    let ci_vec: Vec<f32> = grids.tfine.iter().map(|&upper_bound| {
            let n_steps = ((upper_bound.abs() * 10.0).ceil() as usize).max(100);
            trapezoidal_rule(|u| interp_zero_alloc(&grids.tfine.as_slice().unwrap(), sbi.as_slice().unwrap(), u, &interp_mode), 0.0, upper_bound, n_steps)
        }).collect();
    */
    let ci_vec: Vec<f32> = grids.tfine.iter().map(|&upper_bound| {
        // 1. Define the function (integrand) to be integrated.
        //    It must take an f64 and return an f64.
        let integrand = |u: f64| {
            // Cast `u` to f32 for interpolation, and cast the result back to f64.
            interp_zero_alloc(
                grids.tfine.as_slice().unwrap(),
                sbi.as_slice().unwrap(),
                u as f32, // Cast input to f32
                &interp_mode,
            ) as f64 // Cast result back to f64
        };

        // 2. Set the integration bounds as f64.
        let lower_bound = 0.0f64;
        let upper_bound_f64 = upper_bound as f64;

        // 3. Call `quadrature::integrate`. Notice `n_steps` is gone!
        //    The result of integrate() is f64, so we cast it to f32 for the final vector.
        integrate(integrand, lower_bound, upper_bound_f64,1e-6).integral as f32
    }).collect();

    let afi = ci_vec.iter().map(|&ci_val| (-ci_val).exp()).collect::<Array1<f32>>();

    if is_first_iter {
        ancf.assign(&afi);
    }
    
    // Calculate ta, taxc, and ai from ancf
    let (axc_ancf, axc_tfine): (Vec<f32>, Vec<f32>) = ancf.iter().zip(grids.tfine.iter())
        .filter(|&(&anc, _)| anc >= 0.9 * config.xcmin && anc <= 1.1 * config.xcmax)
        .map(|(a, t)| (*a, *t))
        .unzip();
    let ta_x: Vec<f32> = axc_ancf.into_iter().rev().collect();
    let ta_y: Vec<f32> = axc_tfine.into_iter().rev().collect();

    let taxc: Vec<usize> = grids.xcs.iter().map(|&xc| {
        interp_zero_alloc(&ta_x, &ta_y, xc, &interp_mode).round() as usize
    }).collect();

    let tamax = interp_zero_alloc(&ta_x, &ta_y, config.xcmin, &interp_mode).ceil() as i32;
    
    /*
    let ai_len = (tamax - config.taumin as i32 + 1).max(0) as usize;
    let ai = Array1::from_shape_fn(ai_len, |i| {
        let upper_bound = config.taumin + i as f32;
        let n_steps = (((upper_bound - config.taumin).abs() * 10.0).ceil() as usize).max(100);
        trapezoidal_rule(
            |u| interp_zero_alloc(grids.tfine.as_slice().unwrap(), ancf.as_slice().unwrap(), u, &interp_mode),
            config.taumin,
            upper_bound,
            n_steps,
        )
    });
    */
    let ai_len = (tamax - config.taumin as i32 + 1).max(0) as usize;
    let ai = Array1::from_shape_fn(ai_len, |i| {
        // 1. Define the function (integrand) to be integrated.
        let integrand = |u: f64| {
            interp_zero_alloc(
                grids.tfine.as_slice().unwrap(),
                ancf.as_slice().unwrap(),
                u as f32, // Cast input to f32
                &interp_mode,
            ) as f64 // Cast result back to f64
        };

        // 2. Set the integration bounds as f64.
        let lower_bound = config.taumin as f64;
        let upper_bound = (config.taumin + i as f32) as f64;

        // 3. Call `quadrature::integrate`.
        integrate(integrand, lower_bound, upper_bound, 1e-6).integral as f32
    });
    
    // Calculate ee and bkn
    let afi_slice = &afi.slice(ndarray::s![ (0.0 - config.taumin) as usize .. ]);
    let mut ee = Array2::<f32>::zeros((grids.t[km-1] as usize + 1, grids.t[km-1] as usize + 1));
    for r in 0..ee.nrows() {
        for c in 0..ee.ncols() {
            ee[[r, c]] = afi_slice[c] / afi_slice[r];
        }
    }
    let mut eeup_vec = vec![1.0]; // eeup[0] is a placeholder
    eeup_vec.extend((1..km).map(|k| ee[[grids.t[k - 1] as usize, grids.t[k] as usize]]));
    let eeup = Array1::from_vec(eeup_vec);

    // This is the corrected `bkn` calculation logic
    let mut eer = Array2::<f32>::zeros((km, km));
    eer[[0, 0]] = 1.0;
    for k in 1..km {
        // Correctly place EEup[k] on the superdiagonal
        eer[[k - 1, k]] = eeup[k];
}
let bkn = reads.dot(&eer);


    // --- "Nested for loop from hell" to calculate rate matrices ---
    let mut rmu = Array5::<f32>::zeros((km, ls, ltau, lxc, lm));
    let mut rmune = Array3::<f32>::zeros((km, ls, ltau));
    let mut exps = Array4::<f32>::zeros((km, ls, lxc, lm));
    let mut expsne = Array2::<f32>::zeros((km, ls));
    
    (0..ls).into_iter().for_each(|i| {
        // Manually get the mutable slice for each array at index `i` along Axis(1)
        let mut exps_i = exps.index_axis_mut(Axis(1), i);
        let mut expsne_i = expsne.index_axis_mut(Axis(1), i);
        let mut rmu_i = rmu.index_axis_mut(Axis(1), i);
        let mut rmune_i = rmune.index_axis_mut(Axis(1), i);
        let s = grids.ss[i];

        // The rest of the loop body is IDENTICAL to what was inside your par_for_each closure
        for k in 1..km {
            let t_k = grids.t[k];
            let t_k_minus_1 = grids.t[k-1];
            
            expsne_i[k] = (s * (t_k - t_k_minus_1)).exp();
            
            for (j, &tau) in grids.taus.iter().enumerate() {
                if t_k_minus_1 >= tau {
                    let s_eff = (s - sbi[(tau - config.taumin) as usize]).max(0.005);
                    let ee_idx_tau = tau.max(0.0) as usize;
                    let ee_idx_tk1 = t_k_minus_1 as usize;
                    let ee_val = ee[[ee_idx_tau, ee_idx_tk1]];
                    rmune_i[[k, j]] = (config.rd / config.g) * config.c / s_eff * ee_val * (s * (t_k_minus_1 - tau)).exp();
                }
            }

            for (n, &xc) in grids.xcs.iter().enumerate() {
                for (l, &m) in grids.ms.iter().enumerate() {
                    let ancf_tk1 = ancf[(t_k_minus_1 - config.taumin) as usize];
                    let ekm1 = ancf_tk1 > xc;
                    
                    exps_i[[k, n, l]] = expsne_i[k];
                    if ekm1 {
                        let ancf_tk = ancf[(t_k - config.taumin) as usize];
                        let ek = ancf_tk > xc;
                        let tend = if !ek { taxc[n] as f32 } else { t_k };
                        
                        let ai_tend_idx = (tend - config.taumin).round() as usize;
                        let ai_tk1_idx = (t_k_minus_1 - config.taumin).round() as usize;
                        if ai_tend_idx < ai.len() && ai_tk1_idx < ai.len() {
                            exps_i[[k, n, l]] *= (m * (ai[ai_tend_idx] - ai[ai_tk1_idx] - xc * (tend - t_k_minus_1))).exp();
                        }
                    }

                    for (j, &tau) in grids.taus.iter().enumerate() {
                        if t_k_minus_1 >= tau {
                            let tau_idx = (tau - config.taumin) as usize;
                            let ancf_tau = ancf[tau_idx];
                            let estart = ancf_tau > xc;
                            let mut stau = s;
                            if estart { stau += m * (ancf_tau - xc); }
                            
                            let s_eff = (stau - sbi[tau_idx]).max(0.005);
                            let ee_idx_tau = tau.max(0.0) as usize;
                            let ee_idx_tk1 = t_k_minus_1 as usize;
                            let ee_val = ee[[ee_idx_tau, ee_idx_tk1]];

                            let mut rmu_val = (config.rd / config.g) * config.c / s_eff * ee_val * (s * (t_k_minus_1 - tau)).exp();
                            
                            if estart {
                                let ancf_tk1 = ancf[(t_k_minus_1 - config.taumin) as usize];
                                let ekm1 = ancf_tk1 > xc;
                                let tend = if !ekm1 { taxc[n] as f32 } else { t_k_minus_1 };
                                
                                let ai_tend_idx = (tend - config.taumin).round() as usize;
                                let ai_tau_idx = (tau - config.taumin).round() as usize;
                                if ai_tend_idx < ai.len() && ai_tau_idx < ai.len() {
                                    rmu_val *= (m * (ai[ai_tend_idx] - ai[ai_tau_idx] - xc * (tend - tau))).exp();
                                }
                            }
                            rmu_i[[k, j, n, l]] = rmu_val;
                        }
                    }
                }
            }
        }
    });


    IterationData { ee, eeup, bkn, exps, expsne, rmu, rmune, ai, taxc }
}

/// Estimates the fitness `s` and establishment time `tau` for each lineage in parallel.
fn estimate_mutations_for_lineages(
    reads: &Array2<f32>,
    grids: &Grids,
    precomputed: &PrecomputedData,
    iter_data: &IterationData,
) -> Array2<f32> {
    let n_lin = reads.shape()[0];
    let ls = grids.ss.len();
    let ltau = grids.taus.len();
    let lxc = grids.xcs.len();
    let lm = grids.ms.len();

    // 1. Pre-initialize the result matrix with zeros, just like the Julia code.
    let mut muti = Array2::<f32>::zeros((n_lin, 4));

    // 2. Create a parallel iterator over the MUTABLE rows of the `muti` matrix.
    //    We also enumerate to get the lineage index `l`.
    muti.axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each(|(l, mut muti_row)| {
            // --- This block is for a single lineage `l` ---

            // --- Adaptive with ecology ---
            let mut log_f = Array4::<f32>::zeros((ls, ltau, lxc, lm));
            for i in 0..ls {
                for j in 0..ltau {
                    for n in 0..lxc {
                        for ll in 0..lm {
                            log_f[[i, j, n, ll]] = logp_a(l, i, j, n, ll, reads, precomputed, iter_data);
                        }
                    }
                }
            }
            let pra = logsumexp(log_f.iter().cloned());
            
            // --- Adaptive with no ecology ---
            let mut log_f_ne = Array2::<f32>::zeros((ls, ltau));
            for i in 0..ls {
                for j in 0..ltau {
                    log_f_ne[[i, j]] = logp_ane(l, i, j, reads, precomputed, iter_data);
                }
            }
            let prane = logsumexp(log_f_ne.iter().cloned());

            // --- Neutral ---
            let prn = logp_n(l, reads, &iter_data.bkn, precomputed.kap);
            
            // --- AIC-based model selection ---
            let posteriors = [pra - 4.0, prane - 2.0, prn];
            let mtype = argmax_1d(&posteriors); // 0=eco, 1=adaptive, 2=neutral

            // 3. Use an if/else if structure that only modifies the row if adaptive.
            //    If `mtype` is 2 (neutral), we do nothing, and the row remains zero.
            if mtype == 0 { // Adaptive with ecology
                let (max_i, max_j, max_n, max_ll) = argmax_4d(&log_f);
                muti_row[0] = grids.ss[max_i];
                muti_row[1] = grids.taus[max_j];
                muti_row[2] = grids.xcs[max_n];
                muti_row[3] = grids.ms[max_ll];
            } else if mtype == 1 { // Adaptive, no ecology
                let (max_i, max_j) = argmax_2d(&log_f_ne);
                muti_row[0] = grids.ss[max_i];
                muti_row[1] = grids.taus[max_j];
                // muti_row[2] and muti_row[3] are left as 0.0 by default.
            }
        });

    // 4. Return the now correctly populated matrix.
    muti
}

/// Updates the mean fitness `sbi` and ancestor fraction `ancf` based on the latest mutation estimates.
fn update_mean_fitness_and_ancestry(
    muti: &Array2<f32>,
    sbi_old: &Array1<f32>,
    ancf_old: &Array1<f32>,
    reads: &Array2<f32>,
    r: &Array1<f32>,
    grids: &Grids,
    config: &AppConfig,
    iter_data: &IterationData,
) -> (Array1<f32>, Array1<f32>) {
    let n_lin = reads.shape()[0];
    let kmfine = grids.tfine.len();
    
    // Create interpolators for R and individual reads
    let r_interp_x: Vec<f32> = std::iter::once(config.taumin).chain(grids.t.iter().cloned()).collect();
    let r_interp_y: Vec<f32> = std::iter::once(r[0]).chain(r.iter().cloned()).collect();
    let interp_mode = InterpMode::Extrapolate;

    let reads_interp_x = r_interp_x.clone();

    let mut nsbi = Array1::zeros(kmfine);
    let mut nancf = Array1::zeros(kmfine);

    for k in 1..kmfine {
        let tfine_k = grids.tfine[k];

        let (sbi_k_num, nancf_k_num): (f32, f32) = (0..n_lin).into_par_iter().map(|l| {
            let s = muti[[l, 0]];
            let tau = muti[[l, 1]];
            let xc = muti[[l, 2]];
            let m = muti[[l, 3]];
            let mut s_contrib = 0.0;
            let mut nancf_contrib = 0.0;

            if tfine_k > tau && s > 0.0 {
                let reads_interp_y: Vec<f32> = std::iter::once(reads[[l,0]]).chain(reads.row(l).iter().cloned()).collect();
                let reads_i_k = interp_zero_alloc(&reads_interp_x, &reads_interp_y, tfine_k, &interp_mode);

                let tau_idx = (tau - config.taumin) as usize;
                let mut stau = s;
                let estart = ancf_old[tau_idx] > xc;

                if estart && m > 0.0 {
                    stau += m * (ancf_old[tau_idx] - xc);
                }

                let s_eff = (stau - sbi_old[tau_idx]).max(0.005);
                let ee_idx_tau = tau.max(0.0) as usize;
                let ee_idx_tk = tfine_k.max(0.0) as usize;
                let ee_val = iter_data.ee[[ee_idx_tau, ee_idx_tk]];

                let mut nmut = config.c / s_eff * ee_val * (s * (tfine_k - tau)).exp();

                if estart && m > 0.0 {
                    let ek = ancf_old[k] > xc;
                    let tend = if !ek { iter_data.taxc[grids.xcs.iter().position(|&x| (x-xc).abs() < 1e-6).unwrap_or(0)] as f32 } else { tfine_k };
                    
                    let ai_tend_idx = (tend - config.taumin).round() as usize;
                    let ai_tau_idx = (tau - config.taumin).round() as usize;

                    if ai_tend_idx < iter_data.ai.len() && ai_tau_idx < iter_data.ai.len() {
                        nmut *= (m * (iter_data.ai[ai_tend_idx] - iter_data.ai[ai_tau_idx] - xc * (tend - tau))).exp();
                    }
                }
                
                nmut = nmut.min((config.g / config.rd) * reads_i_k);
                s_contrib = nmut * s;
                nancf_contrib = nmut;
            }
            (s_contrib, nancf_contrib)
        }).reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));

        let ri_k = interp_zero_alloc(&r_interp_x, &r_interp_y, tfine_k, &interp_mode);
        let denominator = (config.g / config.rd) * ri_k;
        if denominator > 0.0 {
            nsbi[k] = sbi_k_num / denominator;
            nancf[k] = 1.0 - (nancf_k_num / denominator);
        }
    }
    nancf[0] = 1.0;
    (nsbi, nancf)
}


fn main() -> Result<(), Box<dyn Error>> {

    // --- 1. Setup and Pre-computation ---
    let config = setup_config();
    let grids = setup_grids(&config);
    
    let mut reads = read_csv_to_ndarray("eco15/simu_3_EvoSimulation_Read_Number.csv")?;
    //let mut reads = read_csv_to_ndarray("eco15/simu_EvoSimulation_Bottleneck_Cell_Number.csv")?;
    let r = preprocess_reads(&mut reads);
    
    let precomputed = precompute_data(&grids, &config);
    let sbi_coarse = calculate_initial_sbi_coarse(&reads, &grids);

    // --- 2. Main Iterative Algorithm ---
    let mut sbmat = Array2::<f32>::zeros((config.niter, grids.tfine.len()));
    let mut ancmat = Array2::<f32>::zeros((config.niter, grids.tfine.len()));

    // Initialize state variables (sbi, ancf) on the fine grid
    let sb_init_x: Vec<f32> = std::iter::once(config.taumin).chain(grids.t.iter().cloned()).collect();
    let sb_init_y: Vec<f32> = std::iter::once(0.0).chain(sbi_coarse.iter().cloned()).collect();
    let mut sbi: Array1<f32> = grids.tfine.mapv(|t| interp_zero_alloc(&sb_init_x, &sb_init_y, t, &InterpMode::Extrapolate));
    let mut ancf = Array1::<f32>::zeros(grids.tfine.len()); // Will be properly initialized in first iter

    for iter in 0..config.niter {
        let t1 = Instant::now();
        println!("Iteration: {}", iter + 1);

        // --- 2a. Update helper matrices based on current `sbi` and `ancf` ---
        let iter_data = update_iteration_data(&sbi, &mut ancf, iter == 0, &reads, &grids, &config);

        // --- 2b. Estimate `s`, `tau`, `xc`, `m` for each lineage ---
        let muti = estimate_mutations_for_lineages(&reads, &grids, &precomputed, &iter_data);

        // --- 2c. Update mean fitness and ancestor fraction using new estimates ---
        let (new_sbi, new_ancf) = update_mean_fitness_and_ancestry(&muti, &sbi, &ancf, &reads, &r, &grids, &config, &iter_data);
        
        // --- 2d. Store results and update state for next iteration ---
        sbi.assign(&new_sbi);
        ancf.assign(&new_ancf);
        sbmat.row_mut(iter).assign(&sbi);
        ancmat.row_mut(iter).assign(&ancf);
        
        println!("Time for iteration: {:.2?}", t1.elapsed());

        if iter == 3 {
            let mut writer = csv::Writer::from_path("muti_results.csv")?;
            for row in muti.rows() {
                writer.write_record(row.iter().map(|&val| val.to_string()))?;
            }
            writer.flush()?;
        }
    }

    // --- 3. Final Output ---
    println!("\nFinal sbmat (last row):\n{:.4}", sbmat.row(config.niter - 1));
    println!("\nFinal ancmat (last row):\n{:.4}", ancmat.row(config.niter - 1));

    let mut writer = csv::Writer::from_path("sbmat_results.csv")?;
    for row in sbmat.rows() {
        writer.write_record(row.iter().map(|&val| val.to_string()))?;
    }
    writer.flush()?;

    let mut writer = csv::Writer::from_path("ancmat_results.csv")?;
    for row in ancmat.rows() {
        writer.write_record(row.iter().map(|&val| val.to_string()))?;
    }
    writer.flush()?;


    Ok(())
}


// --- Helper and Bayesian Functions  ---

fn read_csv_to_ndarray(filepath: &str) -> Result<Array2<f32>, Box<dyn Error>> {
    let mut rdr = csv::ReaderBuilder::new().has_headers(false).from_path(filepath)?;
    let mut records = Vec::new();
    let mut ncols = 0;
    for result in rdr.records() {
        let record = result?;
        let row: Vec<f32> = record.iter().map(|s| s.parse().unwrap_or(0.0)).collect();
        if ncols == 0 { ncols = row.len(); }
        records.extend_from_slice(&row);
    }
    let nrows = records.len() / ncols;
    Ok(Array::from_shape_vec((nrows, ncols), records)?)
}

fn logsumexp<I: Iterator<Item = f32>>(iter: I) -> f32 {
    let vec: Vec<f32> = iter.collect();
    if vec.is_empty() { return f32::NEG_INFINITY; }
    let max_val = vec.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    if max_val.is_infinite() { return max_val; }
    let sum = vec.iter().map(|&x| (x - max_val).exp()).sum::<f32>();
    max_val + sum.ln()
}

fn argmax_1d(data: &[f32]) -> usize {
    data.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i).unwrap_or(0)
}

fn argmax_2d(arr: &Array2<f32>) -> (usize, usize) {
    arr.indexed_iter().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(index, _)| index).unwrap_or((0, 0))
}

fn argmax_4d(arr: &Array4<f32>) -> (usize, usize, usize, usize) {
    arr.indexed_iter().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(index, _)| index).unwrap_or((0, 0, 0, 0))
}

fn median(data: &mut [f32]) -> f32 {
    data.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = data.len() / 2;
    if data.len() == 0 { 0.0 }
    else if data.len() % 2 == 0 { (data[mid - 1] + data[mid]) / 2.0 }
    else { data[mid] }
}

#[inline(always)]
fn bk_a(l: usize, k: usize, i: usize, j: usize, n: usize, ll: usize, reads: &Array2<f32>, iter_data: &IterationData) -> f32 {
    let reads_lk_minus_1 = reads[[l, k - 1]];
    let rmu_val = iter_data.rmu[[k, i, j, n, ll]]; 
    (reads_lk_minus_1 - (1.0 - iter_data.exps[[k, i, n, ll]]) * rmu_val.min(reads_lk_minus_1)) * iter_data.eeup[k]
}

fn bk_ane(l: usize, k: usize, i: usize, j: usize, reads: &Array2<f32>, iter_data: &IterationData) -> f32 {
    let reads_lk_minus_1 = reads[[l, k - 1]];
    let rmu_val = iter_data.rmune[[k, i, j]]; 
    (reads_lk_minus_1 - (1.0 - iter_data.expsne[[k, i]]) * rmu_val.min(reads_lk_minus_1)) * iter_data.eeup[k]
}

#[inline(always)]
fn logexpi(r: f32, bk: f32, kappa: f32) -> f32 {
    let x = 2.0 * (r * bk).sqrt() / kappa;
    let log_bessel_term: f32;
    if x > 5.0 {
        log_bessel_term = -0.9189 - (0.5)*faster::ln(x);
    } else {
        log_bessel_term = faster::ln(bessel_i1_scaled_fast(x));
    }

    - faster::ln(kappa * (1.0 - faster::exp(-bk / kappa))) 
    + 0.5 * faster::ln(bk / r) 
    - (r + bk) / kappa 
    + log_bessel_term 
    + x
}

fn logp_n(l: usize, reads: &Array2<f32>, bkn: &Array2<f32>, kap: f32) -> f32 {
    let km = reads.shape()[1];
    let r_vals = reads.row(l);
    let bk_vals = bkn.row(l);
    
    (0..km).map(|k| {
        logexpi(r_vals[k], bk_vals[k], kap)
    }).sum()
}

/*
fn logp_a(l: usize, i: usize, j: usize, n:usize, ll:usize, reads: &Array2<f32>, precomputed: &PrecomputedData, iter_data: &IterationData) -> f32 {
    let km = reads.shape()[1];
    let mut logp = precomputed.logpriors[i] + precomputed.logpriorm[ll];
    let r_vals = reads.row(l);

    logp += logexpi(r_vals[0], r_vals[0], precomputed.kap);
    for k in 1..km {
        let bk_val = bk_a(l, k, i, j, n, ll, reads, iter_data);
        logp += logexpi(r_vals[k], bk_val, precomputed.kap);
    }
    logp
}
*/

fn logp_a(l: usize, i: usize, j: usize, n:usize, ll:usize, reads: &Array2<f32>, precomputed: &PrecomputedData, iter_data: &IterationData) -> f32 {
    let km = reads.shape()[1];
    
    // UPDATED: Replaced logpriorm with logpriortau
    let mut logp = precomputed.logpriors[i] + precomputed.logpriortau[j] + precomputed.logpriorm[ll];
    
    let r_vals = reads.row(l);

    logp += logexpi(r_vals[0], r_vals[0], precomputed.kap);
    for k in 1..km {
        let bk_val = bk_a(l, k, i, j, n, ll, reads, iter_data);
        logp += logexpi(r_vals[k], bk_val, precomputed.kap);
    }
    logp
}

/*
fn logp_ane(l: usize, i: usize, j: usize, reads: &Array2<f32>, precomputed: &PrecomputedData, iter_data: &IterationData) -> f32 {
    let km = reads.shape()[1];
    let mut logp = precomputed.logpriors[i];
    let r_vals = reads.row(l);
    
    logp += logexpi(r_vals[0], r_vals[0], precomputed.kap);
    for k in 1..km {
        let bk_val = bk_ane(l, k, i, j, reads, iter_data);
        logp += logexpi(r_vals[k], bk_val, precomputed.kap);
    }
    logp
}
*/

fn logp_ane(l: usize, i: usize, j: usize, reads: &Array2<f32>, precomputed: &PrecomputedData, iter_data: &IterationData) -> f32 {
    let km = reads.shape()[1];
    
    // UPDATED: Added the logpriortau term here too
    let mut logp = precomputed.logpriors[i] + precomputed.logpriortau[j];

    let r_vals = reads.row(l);
    
    logp += logexpi(r_vals[0], r_vals[0], precomputed.kap);
    for k in 1..km {
        let bk_val = bk_ane(l, k, i, j, reads, iter_data);
        logp += logexpi(r_vals[k], bk_val, precomputed.kap);
    }
    logp
}