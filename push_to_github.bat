@echo off
REM Vehicle Plate Detection - Automated GitHub Push Script

echo.
echo ========================================
echo Vehicle Plate Detection - GitHub Push
echo ========================================
echo.

REM Configuration
set REPO_URL=https://github.com/Tooba-7687/vehicle_plate_project.git
set REPO_NAME=vehicle_plate_project

echo [1/5] Initializing Git repository...
git init

echo [2/5] Adding remote origin...
git remote remove origin 2>nul
git remote add origin %REPO_URL%

echo [3/5] Adding all files...
git add .

echo [4/5] Committing files...
git commit -m "Initial commit: Vehicle Plate Detection with YOLOv5 and OCR"

echo [5/5] Pushing to GitHub...
git branch -M main
git push -u origin main

echo.
if %ERRORLEVEL% EQU 0 (
    echo ========================================
    echo SUCCESS! Code pushed to GitHub!
    echo Repository: https://github.com/Tooba-7687/vehicle_plate_project
    echo ========================================
) else (
    echo ========================================
    echo ERROR! Push failed. Check messages above.
    echo ========================================
)
echo.
pause
