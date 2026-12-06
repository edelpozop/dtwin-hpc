"""dtwin – HPC Digital Twin based on SimGrid/SMPI for task mapping.

Modules:
  platforms  T1.2  platform generation (Fat-Tree, Dragonfly, Torus)
  topology   T1.2  distance matrices between hosts (physical view)
  traces     T1.1  TI trace capture and communication profile (logical view)
  workloads  T1.1  synthetic traces (workload diversity / domain randomization)
  simulate         re-simulation of a trace with a mapping -> makespan
  mapping          baseline mappers and hop-bytes cost
  env        T2.1  Gymnasium environment (MDP) for the RL agent
"""
