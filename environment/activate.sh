# Prefer this environment's installed dependencies over Isaac Sim prebundles.
export PYTHONPATH="${CONDA_PREFIX}/lib/python3.11/site-packages:${PYTHONPATH}"
export _POSE2INSERT_TMPDIR="${TMPDIR-}"
export _POSE2INSERT_TMPDIR_SET="${TMPDIR+x}"
export TMPDIR=/home/rlc123/.cache/pose_while_inserting/tmp
