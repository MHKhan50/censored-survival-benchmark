"""Figure 1: participant flow (NHANES, STROBE style) and the four public cohorts, then the shared protocol."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from flow_fig import draw

draw(main=[("NHANES 1999-2010 participants\nn = 62,160\nsix survey cycles, linked to the NCHS\nmortality file (follow-up to 2019)", 0.135),
           ("Adults aged 20-79, eligible for linkage\nn = 29,679", 0.085),
           ("NHANES cohort analysed\nn = 26,425 (4,448 deaths)\nage, sex, race/ethnicity, nine blood measures", 0.11),
           ("Same protocol on NHANES and four public cohorts\nACTG 320: 1,151 (96 events); WHAS500: 500 (215);\nGBSG2: 686 (299); flchain: 7,871 (2,166)\n20 random 70/30 splits stratified by event;\npreprocessing and 3-fold tuning on the training part", 0.17)],
     exclusions={0: ("Excluded, n = 32,481\naged under 20: 29,696\naged 80 or over: 2,739\n(age top-coded at 80 or 85)\nnot eligible for linkage: 46", 0.15),
                 1: ("Excluded, n = 3,254\nany of the nine blood\nmeasures missing", 0.1)},
     final=[("Compared with Cox on each split\ndiscrete-time GBM, random survival\nforest, DeepSurv: Uno's C, Harrell's C,\nintegrated Brier score on the test part", 0.15),
            ("Checks on the evaluation\ncensoring-blind GBM, Kaplan-Meier\nfloor, one leaked post-outcome\nvariable (flchain)", 0.15)],
     path="paper/fig_design.pdf")
