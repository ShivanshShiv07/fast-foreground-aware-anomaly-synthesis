import dataset_tools as dtools
import os

def download_btad():
    print("Downloading BTAD dataset to 'data' directory...")
    try:
        # Check if dtools has download. Sometime API changes.
        # But based on search result, this is the way.
        if hasattr(dtools, 'download'):
            dtools.download(dataset='BTAD', dst_dir='data')
            print("BTAD Download complete.")
        else:
             print("dtools.download not found. Checking available methods...")
             print(dir(dtools))
             
    except Exception as e:
        print(f"Download failed: {e}")

if __name__ == "__main__":
    download_btad()
