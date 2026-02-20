# To create the grid_with_label.geojson file run these commands

pip install awscli<br>

mkdir data\raw\worldcover<br>

aws s3 cp s3://esa-worldcover/v100/2020/map/ESA_WorldCover_10m_2020_v100_N48E009_Map.tif data\raw\worldcover --no-sign-request<br>

aws s3 cp s3://esa-worldcover/v200/2021/map/ESA_WorldCover_10m_2021_v200_N48E009_Map.tif data\raw\worldcover --no-sign-request<br>

dir data\raw\worldcover

python -m src.geo.make_worldcover_labels

