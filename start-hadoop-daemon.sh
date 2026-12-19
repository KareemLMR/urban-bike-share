#!/bin/bash

export HADOOP_CONF_DIR="${HADOOP_CONF_DIR:-$HADOOP_HOME/etc/hadoop}"
export HDFS_DEFAULT_FS="${HDFS_DEFAULT_FS:-hdfs://localhost:9000}"
export CITIBIKE_INPUT_GLOB="${HDFS_DEFAULT_FS}/user/hadoop/trip-data-files/"

hdfs --daemon start datanode
hdfs --daemon start secondarynamenode
yarn --daemon start resourcemanager
yarn --daemon start nodemanager
start-dfs.sh
