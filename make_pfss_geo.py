"""
_____________

Anansa Keaton 07/2025

This code takes a start time and an end time and creates a PFSS (Potential Field Source Surface) solution with the GONG Synoptic Maps.
The solution is then converted to a GEO file that includes field line information for that instance, along with the polarity of the field line, 
and the latitude/longitude in Carrington Coordinates. 


syntax
    make_pfss_geo(starttime, endtime, pathname)
    
starttime
    The starting time of the interval in which the GONG files are downloaded. 
    Example: "2020/01/01 00:01:00"
endtime 
    The end time of the interval in which the GONG files are downloaded. 
    Example: "2020/01/01 00:05:00"
pathname
    Path to the download folder that the GEO files are placed. Must be in a string format. 
    Example: '/Path/to/downloads/folder/'

"""

from astropy.io import fits
import numpy as np
import tifffile
import glob

import socket
import sys
import numpy as np
import platform
import os
from time import gmtime, strftime
import astropy.constants as const
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import sunpy.map
from astropy.coordinates import SkyCoord
from sunpy import log
import pfsspy
from pfsspy import coords, tracing
import os

import astropy.units as u
import matplotlib.pyplot as plt
import sunpy.map
from sunpy.net import Fido
from sunpy.net import attrs as a

from tqdm import tqdm
import pfsspy
import pfsspy.utils
import logging
import re 
import os
import shutil
from collections import defaultdict
import re
import glob
import csv
from datetime import datetime
from astropy.time import Time

#np.set_printoptions(threshold=sys.maxsize)
#logging.basicConfig(level=logging.WARNING)

def make_hgeo(fname, x_coords, y_coords, z_coords, **kwargs) :
    logging.basicConfig(level=logging.WARNING)
    #logging.info('***************')
    #logging.info('** MAKE_HGEO ** Entering make_hgeo.py')
    # print(kwargs)

    np.set_printoptions(precision=20)

    # check file extension.  Create file as .geo and save extension for gconvert, if needed
    call_gconvert=0
    if not (fname.endswith('.geo')) :
        logging.warning('** MAKE_HGEO ** Output filename does not end in .geo - will call gconvert after temp file written')
        fname_out=fname
        call_gconvert=1

        # create a temp filename for the geo file.  This file will be removed after the gconvert call. 
        fname=os.path.dirname(os.path.abspath(fname))+'/TMP_make_hgeo_'+strftime("%Y%m%d-%H%M%S", gmtime())+'.geo'


    # convert to np arrays
    x_coords=np.array(x_coords)
    y_coords=np.array(y_coords)
    z_coords=np.array(z_coords)

    if (fname.endswith('bgeo')) :
        system=socket.gethostname()
        if (system == 'gs6064sostia.ndc.nasa.gov') :
            print('** MAKE_HGEO ** ERROR: It looks like you are running this on Ostia')
            print('** MAKE_HGEO **     Houdini is not installed here, so the gconvert call to create a binary file will not work')
            print('** MAKE_HGEO **     If a binary file is required, please run on a machine that has Houdini installed')
            print('** MAKE_HGEO **     This code will continue and create a .geo file, NOT a binary .bgeo file')
            fname=fname[:-4]+'geo'

    # Make a dict of data names and values
    named_vals = {}
    for name, vals in kwargs.items():
        array = np.array(vals)
        # print("** MAKE_HGEO ** INCOMING The list {} has length {} and values: {}".format(name, array.size, vals))
        if array.ndim > 1:
            #logging.info("** MAKE_HGEO ** {} is not a 1D array.  Flattening.".format(name))
            array = array.flatten()
        # print("** MAKE_HGEO ** The list {} has length {} and values: {}".format(name, array.size, array))
        named_vals[name] = array

    n_vars=len(kwargs)

    if (n_vars == 0) :
        print('** MAKE_HGEO ** No user variables provided. Only including coordinates for points') 
    # else:
    #     print('** MAKE_HGEO ** ' + str(n_vars) +' valid user variables provided.')

    # Check if user enters single value for coords(pts), make it into an array the size of the first data variable 
    arr_size=max(x_coords.size,y_coords.size,z_coords.size) 
    if (x_coords.size == 1) :
        x_coords=np.empty(arr_size)*0+x_coords
        print('** MAKE_HGEO ** x_coords is a single value. Filling array with duplicate values to match other coords')
    if (y_coords.size == 1) :
        y_coords=np.empty(arr_size)*0+y_coords
        print('** MAKE_HGEO ** y_coords is a single value. Filling array with duplicate values to match other coords')
    if (z_coords.size == 1) :
        z_coords=np.empty(arr_size)*0+z_coords
        print('** MAKE_HGEO ** z_coords is a single value. Filling array with duplicate values to match other coords')

    # Check to see if coords(pts) or data values are not 1D. Flatted if needed. 
    if x_coords.ndim > 1:
        #logging.info('** MAKE_HGEO ** x_coords is not a 1D array.  Flattening.')
        x_coords=x_coords.flatten()
    if y_coords.ndim > 1:
        #logging.info('** MAKE_HGEO ** y_coords is not a 1D array.  Flattening.')
        y_coords=y_coords.flatten()
    if z_coords.ndim > 1:
        #logging.info('** MAKE_HGEO ** z_coords is not a 1D array.  Flattening.')
        z_coords=z_coords.flatten()

    for name, array in named_vals.items():
        if array.ndim > 1:
            #logging.info('** MAKE_HGEO ** {} is not a 1D array.  Flattening.'.format(name))
            array=array.flatten()

    #logging.info('** MAKE_HGEO ** Checking data types')
    coords_type='fpreal32'
    if (np.issubdtype(x_coords.dtype, np.float64)) or (np.issubdtype(y_coords.dtype, np.float64)) or (np.issubdtype(z_coords.dtype, np.float64)) : 
        coords_type='fpreal64'
    ## data var types will be checked/set when printing. 

    # Check to make sure all array sizes match
    #logging.info('** MAKE_HGEO ** Checking to see that array sizes match (detail attributes do not need to match)')
    arrays_match=1
    if (y_coords.size != x_coords.size) or (z_coords.size != x_coords.size):  
        arrays_match=0
    #logging.info('** MAKE_HGEO **     x_coords size: {}'.format(x_coords.size))
    #logging.info('** MAKE_HGEO **     y_coords size: {}'.format(y_coords.size))
    #logging.info('** MAKE_HGEO **     z_coords size: {}'.format(z_coords.size))

    for name, array in named_vals.items():
        if (array.size != x_coords.size) and (array.size != 0) and not ('detail_attr' in name)  :
            arrays_match=0
        #logging.info('** MAKE_HGEO **     {} size: {}'.format(name, array.size))

    if (arrays_match != 1) :
        print('** MAKE_HGEO ** ERROR: Array sizes do not match')
        print('** MAKE_HGEO ** RETURNING')
        return

    # Building output string - Add coordinates(pts)
    coords_ar = []
    for i in range(len(x_coords)):
        coords_ar.append([x_coords[i], y_coords[i], z_coords[i]])


    #start file
    f=open(fname, 'w')
    #logging.info('** MAKE_HGEO ** Starting to write output file')
    #logging.info('** MAKE_HGEO ** - writing coords')
    txt = '''
    [
        "hasindex",false,
        "pointcount", {csize},
        "vertexcount",0,
        "primitivecount",0,
        
        "topology",[
            "pointref",[
                "indices",[]
            ]
        ],
        "attributes",[
            "pointattributes",[
                [
                    [
                        "scope","public",
                        "type","numeric",
                        "name","P",
                        "options",{{
                            "type":{{
                                "type":"string",
                                "value":"point"
          					}}
          				}}
          			],
          			[
          				"size",3,
          				"storage", "{ctype}" ,
          				"defaults",[
          					"size",1,
          					"storage", "{ctype}"  ,
          					"values",[0]
          				],
          				"values",[
          					"size",3,
          						"storage", "{ctype}"  ,
        						"tuples",{coords}
                            ]
                        ]
    '''.format(csize=str(x_coords.size), ctype=coords_type, coords=str(coords_ar))
    f.write(txt.replace("'", '"'))
   # Building output string - Addding point data values
   
    #logging.info('** MAKE_HGEO ** - writing data attrs')
    if (n_vars > 0):
        for name, array in named_vals.items():
            if not ('detail_attr' in name) :
                new_arr=array.tolist()
                vals_indexes=np.linspace(0,array.size-1,array.size)
                vals_indexes=vals_indexes.tolist()
                # Check data type for data arrays
                if (np.issubdtype(array.dtype, np.float32)):
                    data_type='fpreal32'    
                elif (np.issubdtype(array.dtype, np.float64)):
                    data_type='fpreal64'  
                elif (np.issubdtype(array.dtype, np.int16)):
                    data_type = 'int16'
                elif (np.issubdtype(array.dtype, np.int32)):
                    data_type = 'int32'
                elif (np.issubdtype(array.dtype, np.int64)):
                    data_type = 'int64'
                txt='''
                    ],
                    [
                        [
                '''
                f.write(txt.replace("'", '"'))    
                # Adding string data 
                if (array.dtype.char =='U'):
                    txt='''
                            "scope","public",
                            "type","string",
                            "name","{}",
                            "options",{{
                            }}
                        ],
                        [
                            "size",1,
                            "storage","int32",
                            "strings",{}
                                    ,
                                    "indices",[
                                    "size",1,
                                    "storage","int32",
                                    "arrays",[{}
                    '''.format(np.char.lower(name), new_arr, vals_indexes) #.format(np.char.lower(name), np.array2string(array, separator=',')[1:-1], np.array2string(vals_indexes, separator=','))
                    f.write(txt.replace("'", '"'))
                # Adding non-string data 
                else :
                    txt = '''                            
                            "scope","public",
                            "type","numeric",
                            "name","{}",
                            "options",{{
                            }}
                        ],
                        [
                            "size",1,
                            "storage","{}",
                            "values",[
                                    "size",1,
                                    "storage","{}",
                                    "arrays",[{}
                    '''.format(np.char.lower(name),data_type,data_type,new_arr)   # format(np.char.lower(name),data_type,data_type,np.array2string(array, separator=','))
                    f.write(txt.replace("'", '"'))
                txt= '''                                 
                                    ]
                                ]
                            ]
                '''
                f.write(txt.replace("'", '"'))
    txt= '''
      		]
      ],
      "globalattributes",[
    '''
    f.write(txt.replace("'", '"'))
    # Building output string - Addding detail attributes
    num_detail_attrs=0
    #logging.info('** MAKE_HGEO ** - writing detail attrs')
    if (n_vars > 0):
        for name, array in named_vals.items():
            if (np.issubdtype(array.dtype, np.float32)):
                data_type='fpreal32'    
            elif (np.issubdtype(array.dtype, np.float64)):
                data_type='fpreal64'  
            elif (np.issubdtype(array.dtype, np.int16)):
                data_type = 'int16'
            elif (np.issubdtype(array.dtype, np.int32)):
                data_type = 'int32'
            elif (np.issubdtype(array.dtype, np.int64)):
                data_type = 'int64'

            vals_indexes=np.linspace(0,array.size-1,array.size)
            if ('detail_attr' in name) :
                if (num_detail_attrs != 0): 
                    txt="],"
                    f.write(txt.replace("'", '"'))
                num_detail_attrs+=1
                name=name.replace('detail_attr_','')
                name=name.lower()
                # Detail attribute - strings
                if (array.dtype.char =='U'):
                    # Detail attribtue - strings - array
                    if (array.size > 1):
                        txt='''
                        [
                            [ 
                                "scope","public",
                                "type","stringarray",
                                "name","{}",
                                "options",{{
                                }}
                            ],
                            [
                                "size",1,
                                "storage","int32",
                                "strings",[{}],
                                "indices",[{}
                                ]
                            ]
                        ]
                        '''.format(np.char.lower(name), np.array2string(array, separator=',')[1:-1], np.array2string(vals_indexes, separator=','))
                        f.write(txt.replace("'", '"'))
                    # Detail attribtue - strings - single value
                    else :
                        txt = '''      
                    [   
                        [                      
                            "scope","public",
                            "type","string",
                            "name","{}",
                            "options",{{
                            }}
                        ],
                        [
                            "storage","int32",
                            "size",1,
                            "strings",[{}],
                            "indices",[
                                "size",1,
                                "storage","int32",
                                "arrays",[[0]
                                ]
                            ]
                        ]
                        '''.format(np.char.lower(name),np.array2string(array, separator=','))
                        f.write(txt.replace("'", '"'))
                # Detail attribute - not string
                else:
                    # Detail attribute - not string - array
                    if (array.size > 1):
                        txt = '''   
                    [
                        [
                        "scope","public",
                        "type","arraydata",
                        "name","{}",
                        "options",{{
                            }}
                    ],
                    [
                        "storage","{}",
                        "size",1,
                        "values",[{}
                                ]
                            ]
                        '''.format(np.char.lower(name),data_type,np.array2string(array, separator=','))
                        f.write(txt.replace("'", '"'))
                    # Detail attribute - not string - single value
                    else:
                        txt = ''' 
                    [
                        [
                        "scope","public",
                        "type","numeric",
                        "name","{}",
                        "options",{{
                        }}
                    ],
                    [
                        "size",1,
                        "storage","{}",
                            "defaults",[
                                "size",1,
                                "storage","{}",
                                "values",[0]
                        ],
                            "values",[
                                    "size",1,
                                    "storage","{}",
                                    "arrays",[[{}]
                                ]
                            ]
                        ]

                        '''.format(np.char.lower(name),data_type,data_type,data_type,np.array2string(array, separator=','))
                        f.write(txt.replace("'", '"'))
    txt='''
            ]
        ],
    ]
    '''
    f.write(txt.replace("'", '"'))
    #logging.info('** MAKE_HGEO ** done writing geo file')
   
    # Write output string to file
    #with open(fname, 'w') as f:
    #    f.write(txt.replace("'", '"'))

    # close file
    f.close()

    # Check to see if bgeo was specified (binary file). If so, make the conversion using gconvert

    if (call_gconvert):
        print('** MAKE_HGEO ** Calling convert')
        plat=platform.system()

        if (os.getenv('HOUDINI_VERSION')) :
            print, '** MAKE_HGEO ** HOUDINI_VERSION: ', (os.getenv('HOUDINI_VERSION'))
            h_ver=(os.getenv('HOUDINI_VERSION'))
        else:
            print, '** MAKE_HGEO ** HOUDINI_VERSION env not set on this machine. Setting to 19.0.455'
            h_ver='19.0.455'

        if (plat =='Darwin') or (plat =='darwin'):
            print('** MAKE_HGEO ** It appears you are calling this from a MAC machine - calling gconvert using:')
            cmd='/Applications/Houdini/Houdini{}/Frameworks/Houdini.framework/Versions/Current/Resources/bin/gconvert {} {}'.format(h_ver,fname,fname_out)
            print('** MAKE_HGEO ** gcnvert command: {}'.format(cmd))
            os.system(cmd)
            os.remove(fname)
        if (plat =='Linux') or (plat =='linux'):
            print('** MAKE_HGEO ** It appears you are calling this from a LINUX machine - calling gconvert using:')
            cmd='/opt/hfs{}/bin/gconvert {} {}'.format(h_ver,fname,fname_out)
            print('** MAKE_HGEO ** gcnvert command: {}'.format(cmd))
            os.system(cmd)
            os.remove(fname)
        #print('** MAKE_HGEO ** Output file: '+fname_out)
        if os.path.exists(fname_out):
            print(f'** MAKE_HGEO ** gconvert successfully converted file: {fname_out}')
        else:
            print(f'** MAKE_HGEO ** ERROR: gconvert has FAILED to make file: {fname_out}')

    # else:
    #     logging.info('** MAKE_HGEO ** Output file: '+fname)

    # logging.info('** MAKE_HGEO ** DONE! Exiting make_hgeo.py')
    # logging.info('***************')
    # return

# main pfss solver/ geo file maker *takes the longest
def pfsspy_solvr(files,inputtime1, inputtime2, pathname): 
    for i in tqdm(range(len(files)), desc= (f"Making .geo and .tiff files for time range {inputtime1} to {inputtime2}")): 
        filename = files[i]
        #creating filename
        match = re.search(r'(\d{6})t(\d{4})',filename)
        if match:
            yearnum, time = match.groups()
            year = '20' + yearnum[0:2]
            month = yearnum[2:4]
            day = yearnum[4:]
            hour = time[0:2]
            combined = f'{year}_{month}_{day}_{hour}'
        
        log.setLevel('WARNING')
        gong_map = sunpy.map.Map(files[i])
        nrho = 35
        rss = 2.5
        pfss_in = pfsspy.Input(gong_map, nrho, rss)
        pfss_out = pfsspy.pfss(pfss_in)
        tracer = tracing.FortranTracer()
        r = 1.2 * const.R_sun

        # NOTE: Increase lat or lon steps to concentrate seed points

        # lat = np.linspace(-np.pi / 2, np.pi / 2,15, endpoint=False)
        # lon = np.linspace(0, 2 * np.pi,15, endpoint=False)

        # Latitude points spaced with sine distribution
        ulat = np.linspace(-1,1,30)
        lon = np.linspace(0, 2 * np.pi, 30, endpoint=False)
        lat = np.arcsin(ulat)

        lat, lon = np.meshgrid(lat, lon, indexing='ij')
        lat, lon = lat.ravel() * u.rad, lon.ravel() * u.rad

        seeds = SkyCoord(lon, lat, r, frame=pfss_out.coordinate_frame)

        field_lines = tracer.trace(seeds, pfss_out)

        #storing field line information for attributes
        field_linesdict = {}
        fieldline_list = []
        field_linesdictspherical = {}
        fieldline_listspherical = []
        i=0
        for field_line in field_lines:
            i += 1
            linenum = i

            coords = field_line.coords
            # track longitudinal and latitudinal arrays
            field_linesdictspherical[f'fline{linenum}'] = [coords.lon, coords.lat]
            fieldline_listspherical.append([coords.lon, coords.lat])


            # cartesian coordinates
            coords.representation_type = 'cartesian'
            field_linesdict[f'fline{linenum}'] = [coords.x, coords.y, coords.z]
            fieldline_list.append([coords.x, coords.y, coords.z])


            # cartesian coordinates -> converting to unitless
        for i in range(len(fieldline_list)):
            for j in range(len(fieldline_list[i])):
                fieldline_list[i][j] = fieldline_list[i][j].to_value(u.m)
            # spherical coordinates -> converting to unitless
        for i in range(len(fieldline_listspherical)):
            for j in range(len(fieldline_listspherical[i])):
                fieldline_listspherical[i][j] = fieldline_listspherical[i][j].to_value(u.deg)

        p = []
        for field_line in field_lines:
            polarity = field_line.polarity
            p.append(polarity)
    
        # Collect the lon arrays and track their origin group
        column_datalon = []
        group_indiceslon = []
        for group_id, group in enumerate(fieldline_listspherical):
            lon_array = group[0]  # extract the first array of the group
            if lon_array.size == 0:
                lon_array = np.array([0])
            column_datalon.append(lon_array)
            group_indiceslon.extend([group_id] * len(lon_array))

        # Stack into a single column array (shape n x 1)
        lon_coords = np.concatenate(column_datalon).reshape(-1, 1)

        # Collect the lat arrays and track their origin group
        column_datalat = []
        group_indiceslat = []
        for group_id, group in enumerate(fieldline_listspherical):
            lat_array = group[1]  # extract the first array of the group
            if lat_array.size == 0:
                lat_array = np.array([0])
            column_datalat.append(lat_array)
            group_indiceslat.extend([group_id] * len(lat_array))

        # Stack into a single column array (shape n x 1)
        lat_coords = np.concatenate(column_datalat).reshape(-1, 1)

        # Collect the x arrays and track their origin group
        column_data = []
        group_indices = []
        polarity_values = []

        for group_id, group in enumerate(fieldline_list):
            first_array = group[0]  # extract the first array of the group
            polarity = p[group_id]
            if first_array.size == 0:
                first_array = np.array([0])
            column_data.append(first_array)
            n_rows = len(first_array)
            group_indices.extend([group_id] * len(first_array))
            polarity_values.extend([polarity] * n_rows)

        # Stack into a single column array (shape n x 1)
        x_coords = np.concatenate(column_data).reshape(-1, 1)
       
        # Collect the y arrays and track their origin group
        column_data2 = []
        group_indices2 = []

        for group_id, group in enumerate(fieldline_list):
            second_array = group[1]  # extract the first array of the group
            if second_array.size == 0:
                second_array = np.array([0])
            column_data2.append(second_array)
            group_indices2.extend([group_id] * len(second_array))

        # Stack into a single column array (shape n x 1)
        y_coords = np.concatenate(column_data2).reshape(-1, 1)

        # Collect the z arrays and track their origin group
        column_data3 = []
        group_indices3 = []

        for group_id, group in enumerate(fieldline_list):
            third_array = group[2]  # extract the first array of the group
            if third_array.size == 0:
                third_array = np.array([0])
            column_data3.append(third_array)
            group_indices3.extend([group_id] * len(third_array))

        # Stack into a single column array (shape n x 1)
        z_coords = np.concatenate(column_data3).reshape(-1, 1)

        # makes hgeo files for each timestep
        make_hgeo(f'{pathname}{combined}.geo', x_coords, y_coords, z_coords, latitude = lat_coords, longitude = lon_coords, 
                linenum = group_indices, polarity = polarity_values)
        
#main function call
def make_pfss_geofiles(inputtime1, inputtime2, pathname = None):
    print(f'Downloading GONG Synoptic maps')

    time = a.Time(inputtime1, inputtime2)
    instrument = a.Instrument('GONG')
    results = Fido.search(time, instrument)
    # TODO: Add option for time cadence (every hour, every day etc)
    # if cadence_name = 'hourly':
    #     files = Fido.fetch(results, overwrite=False, path='/svs/projects/PfssPy/PfssFits')
    # else: 
    #     files = Fido.fetch(results(something something), overwrite=False, path='/svs/projects/PfssPy/PfssFits')

    files = Fido.fetch(results, overwrite=False, path='/svs/projects/PfssPy/PfssFits')
    if pathname is None: 
        pathname = '/svs/projects/PfssPy/PfssGeo/'
        print(f"Using default path for .geo files: {pathname}")
    else:
        print(f"Using custom path for .geo files: {pathname}")  

    filesexist = []
    filesnotexist = []
    for i in range(len(files)):
        filename = files[i]
        #creating filename
        match = re.search(r'(\d{6})t(\d{4})',filename)
        if match:
            yearnum, time = match.groups()
            year = '20' + yearnum[0:2]
            month = yearnum[2:4]
            day = yearnum[4:]
            hour = time[0:2]
            combined = f'{year}_{month}_{day}_{hour}'

        # give user option to create new files if files already exist 
        newpathname = f'{pathname}{combined}.geo'
        isExist = os.path.isfile(newpathname) 
        if isExist == True:
            filesexist.append(filename)
        if isExist == False: 
            filesnotexist.append(filename)

    print(f'Found {len(filesexist)} existing files for time range {inputtime1} - {inputtime2}')
    print(f'{len(filesnotexist)} missing files for time range {inputtime1} - {inputtime2}')
    query = input('Would you like to create all new files for this time range? (y/n):')

    if query.lower().strip() in ['y', 'yes']:
        print(f'Making new files for time range {inputtime1} - {inputtime2}')
        pfsspy_solvr(files, inputtime1, inputtime2, pathname)
        create_tiffs()
        check_for_missing(inputtime1, inputtime2)
        create_csv(yearnum)
    else: 
        query = input(f'Would you like to download the data for the {len(filesnotexist)} missing files in time range {inputtime1} - {inputtime2}? (y/n):')
        if query.lower().strip() in ['y', 'yes']:
            files2 = filesnotexist
            print(f'Making {len(files2)} files for time range {inputtime1} - {inputtime2}')
            pfsspy_solvr(files2, inputtime1, inputtime2, pathname)
            create_tiffs()
            check_for_missing(inputtime1, inputtime2)
            create_csv(yearnum)
        else:
            print('Making no files. Quitting.')
            return

            
def create_tiffs():
    # creates tiff files for each time step
    fits_files = glob.glob("/svs/projects/PfssPy/PfssFits/*.fits.gz")

    # Check if any files were found
    if fits_files:
        for file in fits_files:
            #print(file)
            with fits.open(file) as hdulist:
                data = hdulist[0].data.astype(np.float32)

            # Set black and white levels
            black_level = -40.0
            white_level = 40.0

            # Clip and normalize data to [0, 1]
            scaled = np.clip((data - black_level) / (white_level - black_level), 0, 1)
            # Save as 32-bit float TIFF
            # Save as 32-bit float TIFF with 72 DPI metadata

            #saves tiff files in yyyy-mm-dd-hh format
            match = re.search(r'(\d{6})t(\d{2})',file)
            if match:
                yearnum, time = match.groups()
                year = '20' + yearnum[0:2]
                month = yearnum[2:4]
                day = yearnum[4:]
                hour = time
                combined = f'{year}_{month}_{day}_{hour}'
                #print(combined)
            filepath = '/svs/projects/PfssPy/PfssTiffs/'
            tifffile.imwrite(
                f'{filepath}{combined}.tiff',
                scaled,
                resolution=(300, 300))
    
# checks missing files only in the date that was prompted 
def is_in_time_range(date_key, hour, start_time=None, end_time=None):
    if start_time is None and end_time is None:
        return True
    
    # Parse the date_key (yyyy_mm_dd format)
    year, month, day = date_key.split('_')

    file_datetime = datetime(int(year), int(month), int(day), int(hour))

    dt_start = datetime.strptime(start_time, "%Y/%m/%d %H:%M:%S" if ' ' in start_time else "%Y/%m/%d")
    dt_end = datetime.strptime(end_time, "%Y/%m/%d %H:%M:%S" if ' ' in start_time else "%Y/%m/%d")

    if start_time and file_datetime < dt_start:
        return False
    if end_time and file_datetime > dt_end:
        return False
    
    return True

def process_directory(directory, extension, ext_length, start_time=None, end_time=None):
    """Process all files with the given extension in the directory within time range."""
    files_by_date = defaultdict(list)
    total_files_processed = 0
    files_in_range = 0
    
    for filename in os.listdir(directory):
        if filename.endswith(extension):
            total_files_processed += 1
            # Remove the extension
            name_without_ext = filename[:-ext_length]
            
            # Check if filename matches expected format (should be 13 characters: yyyy_mm_dd_hh)
            if len(name_without_ext) == 13 and name_without_ext.count('_') == 3:
                try:
                    # Split the filename
                    parts = name_without_ext.split('_')
                    year, month, day, hour = parts
                    
                    # Create date key
                    date_key = f"{year}_{month}_{day}"
                    
                    # Check if file is within time range
                    if is_in_time_range(date_key, int(hour), start_time, end_time):
                        files_by_date[date_key].append(int(hour))
                        files_in_range += 1
                    
                except ValueError:
                    print(f"Warning: Could not parse filename: {filename}")
    
    print(f"Processed {total_files_processed} total {extension} files")
    print(f"Found {files_in_range} {extension} files within specified time range")
    
    return files_by_date

def analyze_files(files_by_date, file_type, start_time=None, end_time=None):
    """Analyze files by date and identify missing hours within time range."""
    missing_files = []
    complete_days = []
    
    print(f"\nAnalysis of {file_type} files:")
    print("=" * 50)
    
    for date, hours in sorted(files_by_date.items()):
        # For time range filtering, determine which hours should exist in this day
        year, month, day = date.split('_')
        
        # Determine which hours should exist based on time range
        expected_hours_for_day = set()
        for hour in range(24):
            if is_in_time_range(date, hour, start_time, end_time):
                expected_hours_for_day.add(hour)
        
        hours_set = set(hours)
        missing_hours = expected_hours_for_day - hours_set
        
        if missing_hours:
            missing_files.append((date, sorted(missing_hours)))
            print(f"{date}: Missing {len(missing_hours)} hours - {sorted(missing_hours)}")
        else:
            complete_days.append(date)
            expected_count = len(expected_hours_for_day)
            print(f"{date}: COMPLETE ({expected_count}/{expected_count} expected hours present)")
    
    print("\n" + "=" * 50)
    print(f"Summary for {file_type} files:")
    print(f"Total days analyzed: {len(files_by_date)}")
    print(f"Complete days: {len(complete_days)}")
    print(f"Days with missing hours: {len(missing_files)}")
    
    return missing_files, complete_days

# Function to find gaps in hours
def find_gaps(hours):
    hours = sorted(hours)
    gaps = []
    
    for i in range(len(hours) - 1):
        if hours[i + 1] - hours[i] > 1:
            gaps.append((hours[i], hours[i + 1]))
    
    # Check for gaps at the beginning and end
    if 0 not in hours and hours:
        gaps.insert(0, (None, hours[0]))
    
    if 23 not in hours and hours:
        gaps.append((hours[-1], None))
        
    return gaps

# Function to create missing files
def create_missing_files(directory, files_by_date, missing_files, extension):
    print("\n" + "=" * 50)
    print(f"Creating missing {extension} files...")
    
    for date, missing_hours in missing_files:
        available_hours = sorted(files_by_date[date])
        print(f"\n{date}: Creating {len(missing_hours)} missing files")
        
        # Find gaps in the hours
        gaps = find_gaps(available_hours)
        
        for start_hour, end_hour in gaps:
            gap_missing = [h for h in missing_hours if (start_hour is None or h > start_hour) and 
                                                    (end_hour is None or h < end_hour)]
            
            if not gap_missing:
                continue
                
            print(f"  Gap: {start_hour if start_hour is not None else 'START'} -> "
                f"{end_hour if end_hour is not None else 'END'}, "
                f"Missing: {gap_missing}")
            
            # Handle edge cases
            if start_hour is None:
                # Beginning of day (use next available hour)
                source_hour = end_hour
                source_filename = f"{date}_{source_hour:02d}{extension}"
                source_filepath = os.path.join(directory, source_filename)
                
                for missing_hour in gap_missing:
                    new_filename = f"{date}_{missing_hour:02d}{extension}"
                    new_filepath = os.path.join(directory, new_filename)
                    
                    try:
                        shutil.copy2(source_filepath, new_filepath)
                        print(f"  Created: {new_filename} (copied from {date}_{source_hour:02d}{extension})")
                    except Exception as e:
                        print(f"  Error creating {new_filename}: {e}")
                        
            elif end_hour is None:
                # End of day (use previous available hour)
                source_hour = start_hour
                source_filename = f"{date}_{source_hour:02d}{extension}"
                source_filepath = os.path.join(directory, source_filename)
                
                for missing_hour in gap_missing:
                    new_filename = f"{date}_{missing_hour:02d}{extension}"
                    new_filepath = os.path.join(directory, new_filename)
                    
                    try:
                        shutil.copy2(source_filepath, new_filepath)
                        print(f"  Created: {new_filename} (copied from {date}_{source_hour:02d}{extension})")
                    except Exception as e:
                        print(f"  Error creating {new_filename}: {e}")
            
            else:
                # Middle gap with both boundaries
                num_missing = len(gap_missing)
                
                if num_missing % 2 == 0:
                    # Even split
                    from_start = num_missing // 2
                    from_end = num_missing // 2
                else:
                    # Odd split (give extra to lower number)
                    from_start = (num_missing // 2) + 1
                    from_end = num_missing // 2
                
                print(f"    Using {start_hour:02d} for {from_start} files, {end_hour:02d} for {from_end} files")
                
                # Prepare source files
                start_filename = f"{date}_{start_hour:02d}{extension}"
                end_filename = f"{date}_{end_hour:02d}{extension}"
                
                start_filepath = os.path.join(directory, start_filename)
                end_filepath = os.path.join(directory, end_filename)
                
                # Create missing files
                for i, missing_hour in enumerate(sorted(gap_missing)):
                    if i < from_start:
                        # Use start hour as source
                        source_filepath = start_filepath
                        source_hour = start_hour
                    else:
                        # Use end hour as source
                        source_filepath = end_filepath
                        source_hour = end_hour
                    
                    new_filename = f"{date}_{missing_hour:02d}{extension}"
                    new_filepath = os.path.join(directory, new_filename)
                    
                    try:
                        shutil.copy2(source_filepath, new_filepath)
                        print(f"  Created: {new_filename} (copied from {date}_{source_hour:02d}{extension})")
                    except Exception as e:
                        print(f"  Error creating {new_filename}: {e}")
def check_for_missing(inputtime1, inputtime2):
    # Define directory paths and file types
    geo_directory = "/svs/projects/PfssPy/PfssGeo"
    tiff_directory = "/svs/projects/PfssPy/PfssTiffs"


    # Process .geo files
    print("\nChecking for missing .geo files...")
    geo_files_by_date = process_directory(geo_directory, '.geo', 4, inputtime1, inputtime2)
    geo_missing_files, geo_complete_days = analyze_files(geo_files_by_date, '.geo', inputtime1, inputtime2)

    # Process .tiff files
    print("\nChecking for missing .tiff files...")
    tiff_files_by_date = process_directory(tiff_directory, '.tiff', 5, inputtime1, inputtime2)
    tiff_missing_files, tiff_complete_days = analyze_files(tiff_files_by_date, '.tiff', inputtime1, inputtime2)

    # Ask user if they want to create missing .geo files
    if geo_missing_files:
        print(f"\nDays with missing .geo files:")
        for date, missing_hours in geo_missing_files:
            print(f"  {date}: missing hours {missing_hours}")
        
        response = input(f"\nDo you want to create the missing {sum(len(hours) for _, hours in geo_missing_files)} .geo files? (y/n): ")
        if response.lower().strip() in ['y', 'yes']:
            create_missing_files(geo_directory, geo_files_by_date, geo_missing_files, '.geo')
            print(f"\n.geo file creation completed!")
        else:
            print(".geo file creation cancelled.")
    else:
        print("\nNo missing .geo files to create!")

    # Ask user if they want to create missing .tiff files
    if tiff_missing_files:
        print(f"\nDays with missing .tiff files:")
        for date, missing_hours in tiff_missing_files:
            print(f"  {date}: missing hours {missing_hours}")
        
        response = input(f"\nDo you want to create the missing {sum(len(hours) for _, hours in tiff_missing_files)} .tiff files? (y/n): ")
        if response.lower().strip() in ['y', 'yes']:
            create_missing_files(tiff_directory, tiff_files_by_date, tiff_missing_files, '.tiff')
            print(f"\n.tiff file creation completed!")
        else:
            print(".tiff file creation cancelled.")
    else:
        print("\nNo missing .tiff files to create!")



    # TODO: fix missing file finder and add time cadence searcher 
def create_csv(yearnum):
    # creates very inefficent lookup table to handle texture rotation
    fits_files = glob.glob(f"/svs/projects/PfssPy/PfssFits/mrzqs{yearnum[0:2]}*.fits.gz")

    # Prepare data for CSV
    csv_data = []

    # Print all found files
    for file in fits_files:
        with fits.open(file) as hdulist:
            data = hdulist[0].data.astype(np.float32)
            header = hdulist[0].header
            
            # Get CRVAL1 from the header
            crval1 = header.get('CRVAL1', 'N/A')

        # Extract date/time info
        match = re.search(r'(\d{6})t(\d{2})', file)
        if match:
            yearnum, time = match.groups()
            year = '20' + yearnum[0:2]
            month = yearnum[2:4]
            day = yearnum[4:]
            hour = time[0:2]

            combined = f'{year}_{month}_{day}_{hour}'
            #print(combined)
            time_string = combined
            # Create time in yyyy/mm/dd hh:00:00 format
            time_formatted = f'{year}/{month}/{day} {hour}:00:00'
            
            
            # Convert to Modified JD2000 format
            try:
                # Create datetime object
                dt = datetime.strptime(f'{year}-{month}-{day} {hour}:00:00', '%Y-%m-%d %H:%M:%S')
                # Convert to astropy Time object
                astropy_time = Time(dt)
                # Get MJD and convert to Modified JD2000
                jd = astropy_time.jd
                mjd2000 = round(jd-2451544.5, 3)

            except Exception as e:
                print(f"Error converting time for {file}: {e}")
                mjd2000 = 'N/A'
            
            # Add to CSV data
            csv_data.append([time_string, time_formatted, mjd2000, crval1])

    # Write to CSV file
    csv_filepath = '/svs/projects/PfssPy/PfssTiffs/pfss_lookup_table.csv'

    with open(csv_filepath, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        
        # Write header
        writer.writerow(['Time String','Time', 'Time_MJD2000', 'CRVAL1'])
        
        # Write data
        writer.writerows(csv_data)

    print(f"\nCSV lookup table saved to: {csv_filepath}")
    print(f"Total entries: {len(csv_data)}")


if __name__ == "__main__":
    inputtime1 = input("Enter start time (YYYY/MM/DD HH:MM:SS): ")
    inputtime2 = input("Enter end time (YYYY/MM/DD HH:MM:SS): ")
    pathname = input("Enter pathname (press Enter for default path '/svs/projects/PfssPy/PfssGeo/'): ")
    
    # Use None if pathname is empty
    pathname = pathname if pathname.strip() else None
    
    make_pfss_geofiles(inputtime1, inputtime2, pathname)