#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
g++ -std=c++17 -O2 -DHOST_TEST -x c++ -Isoftware software/lab7_bringup.c -o /tmp/lab7_host_model
/tmp/lab7_host_model
