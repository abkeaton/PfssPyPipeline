# Make PfssPy Geo and Tiff Files
This code takes a start time and an end time and creates a PFSS (Potential Field Source Surface) solution with the GONG Synoptic Maps.
The solution is then converted to a GEO file that includes field line information for that instance, along with the polarity of the field line, 
and the latitude/longitude in Carrington Coordinates. 


The file then creates .tiff images with the same name as the .geo files. 

If .geo/.tiff files are missing, the code generates duplicate files of the nearest time stamp and renames them with the missing file(s). 
Type (n) to not generate missing files. 

A lookup table is also generated for the appropriate rotation for the .tiff files in Houdini. 
The lookup table will be saved in the pfsstiffs folder under pfss_lookup_table.csv.


Not claiming this code is particularly clever or efficient, but it gets the job done.

## Installation
PfssPy was originally created by David Stansby (https://pfsspy.readthedocs.io/en/latest/index.html). The project has been archived since 2023, and many libraries are out of date. It requires specific dependencies that will be detailed in requirements.txt. Any other versions will break the program. I've tweaked the code slightly to make it work, so you will need this specific version of pfss. Just copy/paste both the pfsspy and pfss dist.info into site-packages in your env. 




Use:

```bash
pip install -r requirements.txt

```

## Usage
Run the file in terminal using:
```bash
make_pfss_geo.py
```
The code will prompt:
```bash
Enter start time (YYYY/MM/DD HH:MM:SS): 
Enter end time (YYYY/MM/DD HH:MM:SS): 
Enter pathname (press Enter for default path '/svs/projects/PfssPy/PfssGeo/'):
```
The code will look in the current directory if the geo files are already created. It will tell you how many files currently exist in that time range. 

```bash
Would you like to create all new files for this time range? (y/n):
```
Typing (y) downloads the synoptic magnetgrams and creates geo and tiff files, and will overwrite existing files. 

Typing (n) will not write new files.



```bash
Would you like to create {number} missing files for time range {time range}? (y/n):
```
If there are missing files in the time range you requested, you have the option to create those. Typing (n) will exit the program. 


```bash
Making .geo and .tiff files for time range ____________:   3%|██▉
``` 
The main part of the code. Depending on the number of files, this may take a while. 

```bash
Checking for missing .geo files...
Processed 1365 total .geo files
Found 742 .geo files within specified time range
```

The code will check once more for missing .geo and .tiff files. Sometimes GONG doesn't have a magnetogram for the hour needed, so we will have to create and duplicate previous hours to fill in the gaps. 

```bash
Summary for .geo files:
Total days analyzed: 32
Complete days: 30
Days with missing hours: 2
Do you want to create the missing 3 .geo files? (y/n): 
```

Typing (y) will duplicate the files with the closest available geo/tiff file and fill in those hourly gaps. 

```bash
CSV lookup table saved to: /svs/projects/PfssPy/PfssTiffs/pfss_lookup_table.csv

```


A lookup table will be created and saved to the tiffs directory. Because the magnetograms are represented in carrington coordinates, they must be rotated to match with the PFSS solution. In the example Houdini scene, a python looks up the corresponding file name to the current time stamp, and applies the correct z rotation to the texture. 
```bash
Done!
```

## How PfssPy Works


After creating the solution, seed points are created and traced to draw fieldlines. To increase or change the distribution of fieldlines, make your way to this section of the code:

```python
# NOTE: Increase lat or lon steps to concentrate seed points

""" Linearly spaced lat and lon points """

lat = np.linspace(-np.pi / 2, np.pi / 2,15, endpoint=False)
lon = np.linspace(0, 2 * np.pi,15, endpoint=False)

""" Latitude points spaced with sine distribution """
ulat = np.linspace(-1,1,30)
lon = np.linspace(0, 2 * np.pi, 30, endpoint=False)
lat = np.arcsin(ulat)
```
Change these numbers as you prefer. 

Refer to the PfssPy Read the Docs page for more detailed information. 

