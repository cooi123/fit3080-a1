@echo off
setlocal enabledelayedexpansion

REM Create or overwrite the output CSV file with headers
echo Layout,Node Expansions,Path Cost,Time (seconds),Path Length > output.csv

REM Loop over the layouts and run the command
for /L %%i in (0,1,10) do (
    REM Run the Python command and capture the output
    for /f "tokens=*" %%j in ('python pacman.py -l layouts/!strings[%%i]! -p SearchAgent -a fn=q1b_solver,prob=q1b_problem --timeout=5') do (
        set "line=%%j"

        REM Process each line to extract the required information
        if "!line!"=="layouts/q1b_bigCorners.lay" (
            set "layout=!line!"
        )
        if "!line:Number of node expansions=!" NEQ "!line!" (
            for /f "tokens=5" %%a in ("!line!") do set "expansions=%%a"
        )
        if "!line:Path found with total cost=!" NEQ "!line!" (
            for /f "tokens=7" %%a in ("!line!") do set "cost=%%a"
            for /f "tokens=9" %%b in ("!line!") do set "time=%%b"
        )
        if "!line:PathLength=!" NEQ "!line!" (
            for /f "tokens=2 delims=[]" %%a in ("!line!") do set "length=%%a"
        )
    )

    REM Append the extracted information to the CSV
    echo !layout!,!expansions!,!cost!,!time!,!length! >> output.csv
)

endlocal
