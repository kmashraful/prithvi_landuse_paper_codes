"""Project the summer Prithvi-EO-2.0 embedding raster (1,024 bands, EPSG:4326) to the 480 m EPSG:5070 grid.

Nearest-neighbour resampling, so every grid holds one unaltered embedding token.
Input   config.EMBEDDING_INPUT
Output  config.EMBEDDING_RASTER
"""
import time
from osgeo import gdal
import config as C

gdal.UseExceptions()
gdal.SetConfigOption("GDAL_NUM_THREADS", "ALL_CPUS")
gdal.SetCacheMax(4 * 1024 * 1024 * 1024)


def main():
    t0 = time.time()
    opts = gdal.WarpOptions(
        dstSRS="EPSG:5070", xRes=480.0, yRes=480.0, targetAlignedPixels=False, resampleAlg="near",
        outputType=gdal.GDT_Float32, srcNodata="nan", dstNodata="nan", multithread=True, warpMemoryLimit=2048,
        creationOptions=["COMPRESS=ZSTD", "PREDICTOR=3", "TILED=YES", "BLOCKXSIZE=256", "BLOCKYSIZE=256",
                         "BIGTIFF=YES", "NUM_THREADS=ALL_CPUS"])
    gdal.Warp(destNameOrDestDS=C.EMBEDDING_RASTER, srcDSOrSrcDSTab=C.EMBEDDING_INPUT, options=opts)
    ds = gdal.Open(C.EMBEDDING_RASTER)
    gt = ds.GetGeoTransform()
    print(f"{ds.RasterXSize} x {ds.RasterYSize} grids, {ds.RasterCount} bands, {gt[1]:.0f} m "
          f"({time.time() - t0:.0f}s) -> {C.EMBEDDING_RASTER}")


if __name__ == "__main__":
    main()
