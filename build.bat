@echo off
REM ============================================================================
REM Build the shop-floor activity GPU image.
REM
REM Set your Docker Hub username once (either edit DOCKER_USER below, or set it
REM in your environment). Then just run:  build.bat  [tag]
REM
REM   build.bat            -> builds <user>/shopfloor-activity:latest
REM   build.bat v0.1.0     -> builds <user>/shopfloor-activity:v0.1.0
REM ============================================================================
setlocal

if "%DOCKER_USER%"=="" set DOCKER_USER=CHANGEME
set IMAGE_NAME=shopfloor-activity
set TAG=%1
if "%TAG%"=="" set TAG=latest

set IMAGE=docker.io/%DOCKER_USER%/%IMAGE_NAME%

if "%DOCKER_USER%"=="CHANGEME" (
  echo [ERROR] Set your Docker Hub username first:
  echo         set DOCKER_USER=yourname   ^&^&  build.bat
  echo   or edit DOCKER_USER at the top of build.bat
  exit /b 1
)

echo.
echo Building %IMAGE%:%TAG%  (and tagging :latest)
echo ----------------------------------------------------------------------------

docker build -t %IMAGE%:%TAG% -t %IMAGE%:latest .
if errorlevel 1 (
  echo.
  echo [ERROR] Build failed.
  exit /b 1
)

echo.
echo [OK] Built %IMAGE%:%TAG%
echo      Run locally with:  docker compose up app
echo      Push  with:        push.bat %TAG%
endlocal
