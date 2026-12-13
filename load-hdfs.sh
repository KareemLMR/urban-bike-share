#!/bin/bash
set -e

# Unzip trip data files
for z in *-citibike-tripdata.zip; do
  unzip -o "$z"
done

# Create a new directory inside the hdfs filesystem
hdfs dfs -mkdir -p trip-data-files

# Load the unzipped files to the hdfs filesystem
hdfs dfs -put *-citibike-tripdata*.csv trip-data-files/
