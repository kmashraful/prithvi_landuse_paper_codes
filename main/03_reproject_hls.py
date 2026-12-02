"""Project the summer HLS composite to 30 m EPSG:5070, nested in the 480 m grid (16 x 16 pixels per grid).

Average resampling; input value 0 is treated as no data. Band order is kept (B4, B3, B2, B5, B6, B7).
Inputs  config.HLS_INPUT, config.EMBEDDING_RASTER (grid bounds)
Output  config.HLS_RASTER
"""
import time
import rasterio
from osgeo import gdal
import config as C

gdal.UseExceptions()
gdal.SetConfigOption("GDAL_NUM_THREADS", "ALL_CPUS")
gdal.SetCacheMax(4 * 1024 * 1024 * 1024)


def main():
    t0 = time.time()
    with rasterio.open(C.EMBEDDING_RASTER) as e:
        b = e.bounds
        outb = (b.left, b.bottom, b.right, b.top)
    opts = gdal.WarpOptions(
        dstSRS="EPSG:5070", outputBounds=outb, xRes=30.0, yRes=30.0, resampleAlg="average",
        srcNodata=0, dstNodata="nan", outputType=gdal.GDT_Float32, multithread=True, warpMemoryLimit=2048,
        creationOptions=["COMPRESS=ZSTD", "PREDICTOR=3", "TILED=YES", "BLOCKXSIZE=256", "BLOCKYSIZE=256",
                         "BIGTIFF=YES", "NUM_THREADS=ALL_CPUS"])
    gdal.Warp(destNameOrDestDS=C.HLS_RASTER, srcDSOrSrcDSTab=C.HLS_INPUT, options=opts)
    ds = gdal.Open(C.HLS_RASTER)
    print(f"{ds.RasterXSize} x {ds.RasterYSize} pixels, {ds.RasterCount} bands ({time.time() - t0:.0f}s) "
          f"-> {C.HLS_RASTER}")


if __name__ == "__main__":
    main()
