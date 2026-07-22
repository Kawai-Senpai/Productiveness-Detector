@echo off
REM ============================================================================
REM Push the shop-floor activity image to Docker Hub (public registry).
REM
REM Prereqs: you are logged in (`docker login`) and have already built the image
REM (run build.bat first). Set DOCKER_USER as in build.bat.
REM
REM   push.bat            -> pushes :latest
REM   push.bat v0.1.0     -> pushes :v0.1.0 AND :latest
REM ============================================================================
setlocal

if "%DOCKER_USER%"=="" set DOCKER_USER=CHANGEME
set IMAGE_NAME=shopfloor-activity
set TAG=%1
if "%TAG%"=="" set TAG=latest

set IMAGE=docker.io/%DOCKER_USER%/%IMAGE_NAME%

if "%DOCKER_USER%"=="CHANGEME" (
  echo [ERROR] Set your Docker Hub username first:
  echo         set DOCKER_USER=yourname   ^&^&  push.bat
  exit /b 1
)

REM Make sure we're authenticated; docker login is a no-op if already logged in.
echo Checking Docker Hub login...
docker login docker.io
if errorlevel 1 (
  echo [ERROR] docker login failed.
  exit /b 1
)

echo.
echo Pushing %IMAGE%:%TAG%
echo ----------------------------------------------------------------------------
docker push %IMAGE%:%TAG%
if errorlevel 1 ( echo [ERROR] Push of :%TAG% failed. & exit /b 1 )

if not "%TAG%"=="latest" (
  echo Pushing %IMAGE%:latest
  docker push %IMAGE%:latest
  if errorlevel 1 ( echo [ERROR] Push of :latest failed. & exit /b 1 )
)

echo.
echo [OK] Pushed %IMAGE%:%TAG%
echo      Public pull:  docker pull %IMAGE%:%TAG%
endlocal
