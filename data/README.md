# Data directory

Raw Football-Data.co.uk match files are downloaded into `football_data/raw/<season>/` by `python code/01_get_data.py`.

The raw CSVs are intentionally not committed: they are reproducible source inputs and can be retrieved from the publisher. The downloader writes a `manifest.json` recording source URLs and each file's download status. Do not edit the downloaded source files in place; derived datasets belong under `outputs/`.
