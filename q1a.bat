@echo off

setlocal EnableDelayedExpansion

set strings[0]=VI_mediumMaze1_1.lay
set strings[1]=VI_mediumMaze2_1.lay
set strings[2]=VI_mediumMaze3_1.lay
set strings[3]=VI_bigMaze1_1.lay
set strings[4]=VI_bigMaze2_1.lay
set strings[5]=VI_bigMaze3_1.lay


for /L %%i in (0,1,9) do (
    python pacman.py -l layouts/!strings[%%i]! -p Q1Agent -a save_values=True,discount=1,iterations=50 -g StationaryGhost -n 1
)