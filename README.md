# To create the grid_with_label.geojson file run these commands

pip install awscli
mkdir data\raw\worldcover
aws s3 cp s3://esa-worldcover/v100/2020/map/ESA_WorldCover_10m_2020_v100_N48E009_Map.tif data\raw\worldcover --no-sign-request
aws s3 cp s3://esa-worldcover/v200/2021/map/ESA_WorldCover_10m_2021_v200_N48E009_Map.tif data\raw\worldcover --no-sign-request
dir data\raw\worldcover
