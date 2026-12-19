# KelvinHand

KelvinHand uses Pollen Robotics’ open-source Amazing Hand to solve scrambled 3×3 Rubik’s Cubes in MuJoCo. The project combines a Kociemba move planner, three learned manipulation skills, and a supervisor that checks whether each movement succeeded before progressing. It also includes a native Windows deployment stack for the eight Feetech SCS0009 servos, a GAN i4 Leap smart cube, and an overhead USB webcam. [Solver handoff](docs/AMAZINGHAND_HANDOFF.md) · [Windows bring-up](windows_deploy/README_BRINGUP.md)

## How it works

The solver plans face turns from the cube’s sticker state. **Yaw** and **Roll** place the required face on top, then **TurnU** turns that layer. Each actor runs at 20 Hz and uses a 54-value observation built from joint and action histories plus gyro-derived inputs. The overhead camera supplies palm-plane position to the supervisor for seating and recovery checks. In the hardware-fidelity software-in-the-loop (SIL) benchmark, simulated BLE events report layer turns and a simulated webcam supplies noisy, delayed position estimates. [Simulation solver](solve_sim.py) · [SIL solver](solve_sim_sil.py)

## What made sim-to-real difficult

| Challenge | What the sprints found |
| --- | --- |
| **Contact, friction, and magnetic detents** | Keeping one continuous split-cube contact model exposed uncommanded layer slips during whole-cube rotation. The first recorded fixed-physics full-scramble attempt verified only one of 19 planned moves. Later stress tests included variable friction and detent strength, servo torque and slew limits, a 50 ms command delay, and gyro noise and drift. [Early full-solve report](reports/AMAZINGHAND_FULL_SOLVE_REPORT.md) |
| **Handoffs between learned skills** | A cube could drift toward the rear edge of the palm during Yaw or land off-center before Roll. Four forward rolls preserve the cube’s nominal orientation while shifting its seat. Those guards helped lift the development panel from 13/20 in Sprint 8 to 14/20 in Sprint 9. [Sprint 8 taxonomy](reports/sprint8_13of20_taxonomy.md) · [Sprint 9 taxonomy](reports/sprint9_14of20_taxonomy.md) |
| **Primitive scores did not predict full solves** | Sprint 9’s polished Roll checkpoint reached 127/128 on the isolated delayed Warp check, then managed 9/20 with two drops in full solves. Sprint 10 retained the earlier stack at 14/20 on development seeds and 6/10 on unseen seeds. All four holdout failures were Roll detent slips or timeouts. [Sprint 9 results](reports/gate2_sprint9_state.md) · [Sprint 10 holdout taxonomy](reports/sprint10_holdout_taxonomy.md) |
| **Recovering after an in-hand failure** | Sprint 11 added up to three sensor-guided recoveries per simulated solve. After a timeout or a small detent slip, the supervisor can relax the fingers, let the layer settle, reconcile the observed state, and replan. This improved stress performance from 55/100 to 72/100 with zero drops in both runs. [Sprint 11 bring-up report](deploy/HARDWARE_BRINGUP_REPORT.md) |

## Sprint 11 results and deployment status

| Evaluation | Solved | Cube drops |
| --- | ---: | ---: |
| Nominal MuJoCo | 49/50 | 0 |
| Randomized hardware stress, single-shot | 55/100 | 0 |
| Randomized hardware stress, closed-loop recovery | 72/100 | 0 |
| Hardware-fidelity SIL, NumPy actors and simulated sensors | 36/50 | 1 |

The nominal result cleared the 45/50 target. The closed-loop stress result fell short of 85/100, and SIL fell short of 42/50 with zero drops. The standalone NumPy actors matched the deterministic Brax policies within `2 × 10⁻⁶` across 200 test observations per actor. Mean inference in the SIL run was 0.180 ms. [Benchmark and export evidence](deploy/HARDWARE_BRINGUP_REPORT.md)

The Windows mock solved a five-move scramble using all three exported actors, with one recovery and zero missed 50 ms deadlines. Physical servo calibration, live BLE and camera checks, and a physical end-to-end solve remain open. [Mock telemetry](windows_deploy/logs/real_solve_20261217_000731_599559.json) · [Deployment checklist](windows_deploy/README_BRINGUP.md)

## Repository layout

| Path | Contents |
| --- | --- |
| [`docs/`](docs/) | Solver handoff, workspace index, and upstream assembly and printing guides |
| [`reports/`](reports/) and [`benchmarks/`](benchmarks/) | Sprint notes, benchmark summaries, and failure taxonomies |
| [`assets/`](assets/), [`cad/`](cad/), and [`demos/`](demos/) | Images, mechanical designs, and recorded simulation demos |
| [`rss2025/`](rss2025/) and [`checkpoints/`](checkpoints/) | Training code, task environments, and policy checkpoints |
| [`deploy/`](deploy/) and [`windows_deploy/`](windows_deploy/) | NumPy actor exports, SIL helpers, and the Windows hardware stack |
| [`solve_sim.py`](solve_sim.py), [`solve_sim_sil.py`](solve_sim_sil.py), and [`run_gate2_final_evals.sh`](run_gate2_final_evals.sh) | Root entry points for simulation, SIL, and regression evaluation |

Project is licensed under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)


Mechanical design is licensed under a:
[Creative Commons Attribution 4.0 International License][cc-by].
[![CC BY 4.0][cc-by-image]][cc-by]
[![CC BY 4.0][cc-by-shield]][cc-by]

[cc-by]: http://creativecommons.org/licenses/by/4.0/
[cc-by-image]: https://licensebuttons.net/l/by/4.0/88x31.png
[cc-by-shield]: https://img.shields.io/badge/License-CC%20BY-lightgrey.svg



# Upstream Amazing Hand design and build guide

![Patterns](assets/Patterns_Overview.jpg)

Robotic hands are often very expensive and not so expressive. More dexterous ones often need cables and deported actuators in the forearm, i.e.,

The aim of this project is to be able to explore humanoid hand possibilities on a real robot (and Reachy2 is the perfect candidate for that !) with moderate cost.
=> Wrist interface is designed for Reachy2's wrist (Orbita 3D), but it can be easily adapted to other robot's wrist...

![Reachy](assets/Reachy.jpg)

Amazing Hand is:
- 8 dofs humanoid hand with 4 fingers
- 2 phalanxes per finger articulated together
- flexible shells almost everywhere
- All actuators inside the hand, without any cables
- 3D printable
- 400g weight
- low-cost (<200€)
- open-source

[AmazingHand_Overview](/docs/AmazingHand_Overview.pdf)

![Hand Overview](assets/Hand_Overview.jpg)
Each finger is driven by a parallel mechanism. 
That means 2x small Feetech SCS0009 servos are used to move each finger in flexion/extension and abduction/adduction

![Finger Overview](assets/Finger_Overview.jpg)


Two control methods are available:
- Use a serial bus driver (Waveshare i.e.) + Python script
- Use an Arduino + Feetech TTL Linker

Detailed explanations are available for both ways, and basic demo software is also available.
Up to you !

##
## UPDATE : Amazing Hand become **enhanced**, follow the branch "Amazing Hand Enhanced" : https://github.com/pollen-robotics/AmazingHand/tree/Amazing-Hand-Enhanced/AmazingHand_Enhanced

## Table of contents

- [Build Resources](#build-resources)
    - [BOM (Bill Of Materials)](#bom-bill-of-materials)
    - [CAD Files and Onshape document](#cad-files-and-onshape-document)
    - [Assembly Guide](#assembly-guide)
    - [Run_basic_Demo](#run-basic-demo)    
- [Disclaimer](#disclaimer)
- [AmazingHand advanced Demo](#amazinghand-advanced-demo)   
- [Don't want to build it by yourself? Kits are available!](#don't-want-to-build-it-by-yourself-?)    
- [Project Updates & Community](#project-updates-&-community)
    - [To Do List](#to-do-list)
    - [FAQ](#faq)
    - [Contact](#contact)
    - [Thank you](#thank-you)


# Build Resources
## BOM (Bill Of Materials)
List of all needed components is available here:  
[AmazingHand BOM](https://docs.google.com/spreadsheets/d/1QH2ePseqXjAhkWdS9oBYAcHPrxaxkSRCgM_kOK0m52E/edit?gid=1269903342#gid=1269903342)  
![BOM](assets/BOM.jpg)

And remember to add control choice cost (2 options detailed previously)


Details for custom 3D printed parts are here: 
[3Dprinted parts](https://docs.google.com/spreadsheets/d/1QH2ePseqXjAhkWdS9oBYAcHPrxaxkSRCgM_kOK0m52E/edit?gid=2050623549#gid=2050623549)

![3Dparts](assets/3Dparts.jpg)

Here is a guide explaining how to print all the needed custom parts:
[=> 3D Printing Guide](/docs/AmazingHand_3DprintingTips.pdf)
![3DPrint_example](/assets/3DPrint.jpg) 



## CAD Files and Onshape document
STL and Steps files can be found [here](https://github.com/pollen-robotics/AmazingHand/tree/main/cad) 

Note that fingers are the same if you want to build a left hand, but some parts are symmetrical. Specific right hand parts are preceded by an "R", and other left hand parts by an "L".

![Heart](/assets/Heart.jpg)

Everyone can access the Onshape document too:   
[Link Onshape](https://cad.onshape.com/documents/430ff184cf3dd9557aaff2be/w/e3658b7152c139971d22c688/e/bd399bf1860732c6c6a2ee45?renderMode=0&uiState=6867fd3ef773466d059edf0c)  

Note that predefined positions are available in the "named position" tooling, with corresponding servo angles

![Onshape&Named_Pos](/assets/Named_Pos.jpg)  

## Assembly Guide

Assembly guide for the Amazing Hand in combination with standard components in the BOM is here:  
[=> Assembly Guide](/docs/AmazingHand_Assembly.pdf)  
![Assembly_example](/assets/Assembly.jpg)  

You will need a simple program / script to calibrate each finger, available here:
- With Python & Waveshare serial bus driver: [here](https://github.com/pollen-robotics/AmazingHand/tree/main/PythonExample)
- With Arduino & TTLinker: [here](https://github.com/pollen-robotics/AmazingHand/tree/main/ArduinoExample)


Note that this assembly guide is for a standalone right hand.

If you need to build a standalone left hand, you can keep the same IDs for servo locations, and select if it's a right or left hand in the software.


## Run basic Demo

A basic demo is available with both Python & Arduino.

You will need an external power supply to be able to power the 8 actuators inside the hand.

If you don't have one already, a simple external power supply could be a DC/DC 220V -> 5V / 2A adapter with jack connector.
Check on the BOM list:
[AmazingHand BOM](https://docs.google.com/spreadsheets/d/1QH2ePseqXjAhkWdS9oBYAcHPrxaxkSRCgM_kOK0m52E/edit?gid=1269903342#gid=1269903342) 

- Python script: "AmazingHand_Demo.py" [here](https://github.com/pollen-robotics/AmazingHand/tree/main/ArduinoExample)
  
- Arduino program: "AmazingHand_Demo.ino" [here](https://github.com/pollen-robotics/AmazingHand/tree/main/PythonExample)


https://github.com/user-attachments/assets/485fc1f4-cc57-4e59-90b5-e84518b9fed0

## You need both right & left hands on the same bus ?

If you need to build both right and left hands to plug them on a robot, you will have to attribute different IDs for right and left hands. You can't have same ID for different servos on the same serial bus...
Very important thing is to keep same assembly order for servos, but set them different IDs than for the right hand, as follows:
![IDs](assets/Both_Hands-IDs.jpg)

Specific software is also needed, in order to drive each hand independently.
This simple demo runs the same hand patterns on both hands simultaneously, but it's only available in Python:
"AmazingHand_Demo_Both" [here](https://github.com/pollen-robotics/AmazingHand/tree/main/PythonExample)

# Disclaimer

I noticed some variations between theoretical angles for Flexion / Extension, Abduction / Adduction and angles in real life prototypes. This is probably due to several sources of variation (3D printed parts are not perfect, balljoint rods are manually adjusted one by one, servo horn rework, flexibility of plastic parts...).

This design has not yet been tested for long and complex prehensile tasks. Before being able to grasp objects safely (that means without damaging servos or mechanical parts), a kind of smart software needs to be built.
SCS0009 servos have smart capabilities as:
- Torque enable / disable
- Torque feedback
- Current position sensor
- Heat temperature feedback
- ...


# AmazingHand advanced Demo
[![Tracking demo](https://img.youtube.com/vi/U0TfeG3ZUto/maxresdefault.jpg)](https://www.youtube.com/watch?v=U0TfeG3ZUto)

For more advanced usage using inverse/forward kinematics there are several examples in the [Demo](Demo) directory along with some useful tools to test/configure the motors.



# Don't want to build it by yourself?
=> Kits are available here :

Seeed Studio :
https://www.seeedstudio.com/Amazing-Hand-Right-Hand-The-Open-Source-Robotic-Hand-Developer-Kit.html

WowRobo :
https://shop.wowrobo.com/products/amazing-hand-the-open-source-robotic-hand-kit



# Project Updates & Community
## Updates from community

- ### Amazing Base for the amazing hand : 
![Base](assets/Base.jpg)
STL or Step file can be found [here](https://github.com/pollen-robotics/AmazingHand/tree/main/cad) 

- ### Specific Chinese BOM available here :
[Chinese BOM](https://docs.google.com/spreadsheets/d/1fHZiTky79vyZwICj5UGP2c_RiuLLm89K8HrB3vpb2h4/edit?gid=837395814#gid=837395814)

Thanks to Jianliang Shen !

- ### Amazing Hand Control : Python GUI and CLI tools for controlling the AmazingHand
Key features :
- Control the fingers independently
- Real time monitoring of servo feedbacks
- Create custom animations by saving positions and replaying them sequentially
  
![AmazingHandControl](assets/AmazingHandControl.jpg)

Link to repository : [Link](https://github.com/Betatester777/AmazingHandControl)

Thanks to Betatester777 !

- ### Amazing hand with SG90 servos + force control setup 🔥

![Force_control](/assets/Force_control.jpg)
![Force_control_setup](/assets/Force_control_setup.jpg)

GitHub with code: (https://github.com/joanbox24/AmazingHand-with-sg90-servo-force-control)

- ### Amazing hand interface for SO-Arm 🔥

![SoHand](/assets/SoHand.jpg)

STL or Step file can be found [here](https://github.com/pollen-robotics/AmazingHand/tree/main/cad)
Or directly on onshape workspace, folder "community update"


## To Do List
- Design small custom pcb with serial hub and power supply functions, to fit everything in the hand
- Test with prehensile tasks 
      => Add smarter behaviour for closing hand, based on available motors feedbacks
- Study possibility to have 4 different fingers length, or add a 5th finger
- Study possibility to use STS3032 Feetech motors instead of SCS0009
      => Stronger for quite the same volume, but servo horn is different
- Study possibility to add compliancy by replacing rigid links to springs
- Add fingertip sensor to push one step higher smart control


## FAQ
WIP

## Contact

You can reach public discord channel here : 
[Discord AmazingHand](https://discord.com/channels/519098054377340948/1395021147346698300)

Or 
[Contact me or Pollen Robotics](/docs/contact.md)

## Thank you
Huge thanks to those who have contributed to this project so far:
- [Steve N'Guyen](https://github.com/SteveNguyen) for beta testing, Feetech motors integration in Rustypot, Mujoco/Mink and hand tracking demo
- [Pierre Rouanet](https://github.com/pierre-rouanet) for Feetech motors integration in pypot  
- [Augustin Crampette](https://fr.linkedin.com/in/augustin-crampette) & [Matthieu Lapeyre](https://www.linkedin.com/in/matthieulapeyre/) for open discussions and mechanical advices
