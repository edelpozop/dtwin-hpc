# Data

Measured and simulated values behind the results of the paper, all from the C3 cluster
(Universidad Carlos III de Madrid). Times are in seconds unless the column name says
otherwise. Measured times are the run time between `MPI_Init` and `MPI_Finalize`
(`build-native/libmpi_timer.so`); simulated times are the makespan of the replay.

Some column names are in Spanish. Glossary:

| Column | Meaning |
|---|---|
| `procesos`, `np` | number of MPI processes |
| `procesos_por_nodo`, `ppn` | processes per node |
| `nodos` | number of nodes |
| `colocacion` | placement: `r128`, `r64`, `r32`, `r16` = 128/64/32/16 processes per node on consecutive nodes; `r32rep` = 32 per node on 16 nodes spread over the four leaves; in the sweeps `compact`/`spread` |
| `variante` | `gemelo` = the twin (trace captured at 128 per node + occupancy profile); `traza propia` = trace captured in that same placement |
| `red`, `plataforma` | network model: `c3-uc3m` (aggregated uplinks, optimistic bound) or `c3-uc3m-cables` (one link per cable, D-mod-K routes, pessimistic bound) |
| `medido_s` / `simulado_s` | measured / simulated time |
| `tiempo_simulacion_s` | wall-clock time of the simulation |
| `captura_por_nodo` | processes per node of the run that was traced |
| `horas_nodo` | node-hours (nodes x time) |
| `lista_nodos` | nodes used (`srvNN`) |
| `fuente`, `rep` | Slurm job of the measurement and repetition |
| `posicion`, `modelo`, `prueba` | pair placement, model variant and benchmark of the calibration |
| `pares` | number of communicating pairs |
| `colectiva`, `algoritmo` | collective and SMPI algorithm; `ucc_s`/`tuned_s`: measured with HPC-X (UCC) / Open MPI tuned |
| `sin_traza_s` / `con_traza_s` / `sobrecoste_pct` | run time without / with the tracer and overhead |
| `retraso_pct`, `expulsiones_s`, `expulsion_media_ms` | time lost waiting for the core, preemptions per second and mean preemption length |

Files:

| File | Content |
|---|---|
| `c3_calibration_pingpong.csv`, `c3_calibration_congestion.csv`, `c3_factors.txt` | network calibration: OSU latency/bandwidth and congestion between leaves, measured and simulated; fitted factors |
| `c3_uplinks.csv`, `c3_node_memory.csv` | uplinks between leaves and shared memory inside a node |
| `c3_collectives.csv` | collectives measured with the production MPI and simulated with each SMPI algorithm |
| `c3_synthetic.csv`, `c3_synthetic_own_trace.csv`, `c3_occupancy_profile.csv` | synthetic applications with 256 processes at 128 to 8 processes per node |
| `c3_sched.csv` | preemptions of the processes on full and partly used nodes |
| `c3_tracer_overhead.csv` | overhead of the tracer |
| `c3_apps*.csv` | the five applications with 512 processes in five placements (versions of the model: `_v2`, `_v3`, `_occ`, `_model2`; Quantum ESPRESSO: `_qe*`; Quicksilver with 102.4 M particles: `_qs102*`; AMG: `_amg`; 1024 processes: `_p1024*`) |
| `c3_sweep*.csv` | placement sweep with the twin (512 processes, 4 to 32 nodes, compact and spread) |
| `c3_curve16.csv`, `c3_curve8.csv` | measured: fixed allocation of 16 and 8 nodes, 16 to 1024 processes |
| `c3_curve16_sim*.csv`, `c3_curve16_f1*.csv` | twin for the fixed allocations and fitted f(1) of the occupancy profile (`_fit1`: linear in log2 below 16 per node; `_fit1sat`, `_qssat`: memory-bandwidth saturation; `_n8pred*`: 8 nodes, predicted before the runs) |
| `c3_policies.csv` | time lost by each policy (Slurm default, fixed spreading, twin) with respect to the best measured configuration |
| `c3_comm_<app>.npz` | bytes and messages exchanged by every pair of the 512 ranks (point-to-point and collectives on sub-communicators), from the full-node traces |
| `c3_mapping_metrics.csv` | default order, Scotch and TopoMatch mappings: share of bytes between nodes and leaves, weighted tree cost relative to the default order |
| `c3_mapping.csv` | measured times of the three rank orders (best and mean of two runs) and change with respect to the default order |
