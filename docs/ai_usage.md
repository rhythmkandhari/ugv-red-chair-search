# AI usage note

I used Claude Code (Claude Sonnet 5.5) throughout, working step by step with it and checking each result.
It wrote most of the code and the first drafts of these documents. I chose the design (own navigation instead
of Nav2, fine-tuned YOLO11n, colour only for identity, camera-only range), approved each stage of the
detector training (data, plan, results, final test), and read the traces of every failed trial.

What the AI did well: building the simulated world and chair, an auto-labelled dataset (1,716 frames),
the training pipeline with a locked test set, finding a crash in Gazebo's LiDAR plugin with a debugger, and
catching that the simulator's default odometry was really ground truth.

**One example where the AI was wrong.** It first made the chair a solid box, and the pretrained detector
found it in 0 of 30 frames. The AI had assumed a colour-matched box would be "good enough" to label as a
chair. I only found the problem when I measured detections; a slatted back and round legs fixed it.
A second case: its first colour test counted only coloured pixels, so the red barrel seen through a grey
chair's open back made the grey chair "red" and the robot stopped at the wrong chair (seed 1011). Measuring
red as a share of the whole box fixed it.

I can explain and edit every file listed in the README without the AI.
