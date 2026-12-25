import argparse
import gc
import io
import json
import os
import re
import sys
from collections import defaultdict
from contextlib import contextmanager, redirect_stdout
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import boto3
import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.warp import Resampling, reproject
from tqdm import tqdm
from tqdm.contrib import DummyTqdmFile
print('========================success=======================')