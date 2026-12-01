# Journal extension — what is still unoccupied

**Date:** 21 October 2026. Filed from a primary-source pass (arXiv API, OpenAlex, official dataset pages, a few open PDFs). IEEE Xplore was not opened. Scopus was not queried. Paywalled PDFs were not read. Abstracts that came only from OpenAlex are marked.

This note does not replace [`literature_matrix.md`](literature_matrix.md). It records what that matrix did not search: public datasets, and papers that already cross-check navigation spoofing in a UAV swarm. The kill rules for the TVT follow-on stay as agreed. This file is why the spoofing sentence cannot be "we cross-check positions with inter-vehicle range."

The accepted paper is Sang Xing et al., _LLM-Enhanced Resilient UAV Swarm Operations in Low-Altitude Wireless Networks_, IEEE Transactions on Vehicular Technology, DOI 10.1109/TVT.2026.3718348. One central Llama 3.2 3B, a severity blend, communication jamming, obstacles. GPS and IMU are assumed intact.

## The conjunction that is still unpublished

No paper in this pass does all of the following together: one LLM proposal per vehicle, admitted only through a receiver-side Byzantine filter and a deterministic safety envelope, under a modelled jam or spoof channel, with closed-loop UAV mission metrics.

The pieces are published separately. Citing them is required. Claiming any one piece as the contribution is not.

| Piece                                 | Already published                                     | What it does not do                                                   |
| ------------------------------------- | ----------------------------------------------------- | --------------------------------------------------------------------- |
| One LLM per robot                     | LLM2Swarm, Strobel, Dorigo, Fritz, arXiv:2410.11387   | No Byzantine sender, no actuator gate, no jammer, no UAV mission time |
| Deterministic filter on a central LLM | SkySim, Shibu et al., arXiv:2602.01226                | One Gemini model, potential-field gate, no Byzantine peer, no jammer  |
| On-device LLM plus an override        | SafeGPT, Ahn et al., arXiv:2504.10831                 | Learned battery filter, no peer vote, no jammer                       |
| Receiver-side Byzantine LLM filter    | Self-Anchored Consensus, Lee et al., arXiv:2605.09076 | No airframe and no actuator                                           |
| Central LLM blend under jamming       | The TVT paper above                                   | One supervisor. Navigation sensing assumed intact                     |

## Spoofing cross-check is occupied

A receiver that compares a reported position with inter-vehicle range is already a published defense. The follow-on may use that check as a gate input. It may not present the check as new.

- **Bi et al., IEEE Transactions on Information Forensics and Security, 2024**, vol. 19, pp. 1883–1895, DOI 10.1109/TIFS.2023.3341398, arXiv:2312.03787. Reported positions plus inter-UAV distances, solved as a semidefinite program, with neighbour tests, against distributed, colluding, and mixed spoofers. Simulation. No LLM.
- **Meng, Zhang, Yang, and Yang, Drones 7(7):461, 2023**, DOI 10.3390/drones7070461. Cooperative positioning detects one or several spoofing sources and keeps the formation on task. No LLM.
- **Park and Yoo, arXiv:2608.06885, 2026.** Relative-geometry checks are blind to a common translation that preserves pairwise distances. Recovery uses inter-drone ranges, a trusted-anchor subset, and Byzantine-robust fitting, in ArduPilot SITL and Gazebo. Median position error 0.39 m under about 10.1 m of GNSS drift (20 seeds). No LLM.
- **Tariq and Shaukat, Frontiers in Communications and Networks, 2026**, DOI 10.3389/frcmn.2026.1760543. An LLM confirms a spoof alarm and formation control then prefers trusted data. The LLM is a confirmation layer, not a per-vehicle proposal behind an admission gate.

**Required control.** The spoof matrix includes one common-mode shift of every vehicle by the same vector. Pairwise range stays consistent, so the residual must not fire. Park and Yoo is the objection if that row is missing. The signed-insider row (one vehicle, re-signed false position, blend follows it, gate drops it) is the row this paper can still own, and only as part of the admission comparison against the TVT blend.

## Public artifacts cannot host the headline

No public object contains swarm dynamics, obstacles, a jammer or spoofer, and a socket for this controller. Trace sets cannot produce mission time. Dynamics simulators can host a controller and do not ship an electronic-warfare scenario. That is why this manuscript stays on Swarm Squad, and a public-simulator paper is later.

Traces, unusable for a new controller's mission time:

- TEXBAT, Humphreys et al., ION GNSS 2012, https://radionavlab.ae.utexas.edu/texbat/. Single-receiver GPS IF recordings.
- OAKBAT, Albright et al., ION GNSS+ 2020, DOI 10.13139/ORNLNCCS/1664429. Single-chain GPS recordings.
- UAV Attack Dataset, Whelan et al., IEEE DataPort, DOI 10.21227/00dg-0d12. Single-airframe logs.
- VeReMi, van der Heijden et al., DOI 10.1007/978-3-030-01701-9_18. Ground-vehicle traces.
- Synthetic 5G UAV attack traces, Viana et al., arXiv:2211.09706. RSSI and SINR series.

Closed-loop simulators with no jammer and no spoofer in the box:

- AirSim, Shah et al., arXiv:1705.05065, https://github.com/microsoft/AirSim. Archived; successor https://github.com/iamaisim/ProjectAirSim.
- gym-pybullet-drones, Panerati et al., IROS 2021, DOI 10.1109/IROS51168.2021.9635857.
- OmniDrones, Xu et al., IEEE RA-L, DOI 10.1109/LRA.2024.3356168.
- FlyNetSim, Baidya, Shaikh, and Levorato, ACM MSWiM 2018, DOI 10.1145/3242102.3242118. ArduPilot plus ns-3. Closed-loop link degradation from extra traffic. No electronic-warfare scenario, pinned to Ubuntu 16.04.

Same journal, no LLM: Xiang et al., IEEE TVT, DOI 10.1109/TVT.2023.3333054, swarm power and path under malicious jamming.

## What this pass does not allow

- "Distributed LLMs beat a central supervisor on mission time under jamming" is unpublished, and it is not runnable on a public jammer-plus-dynamics artifact. It stays a pre-registered ablation in this simulator, withdrawn if it loses.
- "A deterministic gate refuses unsafe blended commands and contains one Byzantine peer" is unpublished as that conjunction. A reviewer can call it an integration of SkySim, SafeGPT, LLM2Swarm, Self-Anchored Consensus, and the TVT blend. The contested channel and the head-to-head against that blend are what keep it attached to this paper.
- "Vehicles cross-check navigation spoofing" is published. See the four citations above.

## Corrections

None yet. Append a dated block here when a later reading falsifies a row. Do not edit the row in place.
