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
| `c3_calibracion_pingpong.csv`, `c3_calibracion_congestion.csv`, `c3_factores.txt` | network calibration: OSU latency/bandwidth and congestion between leaves, measured and simulated; fitted factors |
| `c3_fase2b_subidas.csv`, `c3_fase2b_nodo.csv` | uplinks between leaves and shared memory inside a node |
| `c3_colectivas.csv` | collectives measured with the production MPI and simulated with each SMPI algorithm |
| `c3_fase4.csv`, `c3_fase4_traza_propia.csv`, `c3_perfil_ocupacion.csv` | synthetic applications with 256 processes at 128 to 8 processes per node |
| `c3_sched.csv` | preemptions of the processes on full and partly used nodes |
| `c3_sobrecoste_trazador.csv` | overhead of the tracer |
| `c3_fase5*.csv` | the five applications with 512 processes in five placements (versions of the model: `_v2`, `_v3`, `_occ`, `_modelo2`; Quantum ESPRESSO: `_qe*`; Quicksilver with 102.4 M particles: `_qs102*`; AMG: `_amg`; 1024 processes: `_p1024*`) |
| `c3_barrido*.csv` | placement sweep with the twin (512 processes, 4 to 32 nodes, compact and spread) |
| `c3_curva16.csv`, `c3_curva8.csv` | measured: fixed allocation of 16 and 8 nodes, 16 to 1024 processes |
| `c3_curva16_sim*.csv`, `c3_curva16_f1*.csv` | twin for the fixed allocations and fitted f(1) of the occupancy profile (`_fit1`: linear in log2 below 16 per node; `_fit1sat`, `_qssat`: memory-bandwidth saturation; `_n8pred*`: 8 nodes, predicted before the runs) |
| `c3_politicas.csv` | time lost by each policy (Slurm default, fixed spreading, twin) with respect to the best measured configuration |
