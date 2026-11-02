# This script is for data preparation. It includes the entire feature table creation, as well as the feature selection pipeline.

import numpy as np
from collections import defaultdict
from radiomics import featureextractor
import SimpleITK as sitk
from pathlib import Path
from typing import Dict
from featurevectors import StaticRadiomics, MultiphaseRadiomics, TimeSeriesRadiomics, EngineeredTempRadiomics
from sklearn.feature_selection import VarianceThreshold, SelectKBest
from scipy.stats import mannwhitneyu
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import ast
import gzip
import shutil
import tempfile

def variancefilter(x, feature_names, threshold: float=0.0): # helper function to use sklearn variance filter
    vf = VarianceThreshold(threshold=threshold) # transforms across the columns, as we would want (variance along the same feature across the patients)
    x_filtered = vf.fit_transform(x)
    feature_names_filtered = np.array(feature_names)[vf.get_support()]
    return x_filtered, feature_names_filtered, vf

def pearsonfilter(x, feature_names, threshold: float=0.7): # 0.3 base taken from Huang et al. review, since a threshold of 0.3 is harsh and will remove many features. 0.85 for Kovacevic et al. prob meant 0.7 from huang et al
    # remove highly correlated features 
    corr_matrix = np.corrcoef(x, rowvar=False) # output symmetric corr matrix. features x features
    retain = np.ones(x.shape[1], dtype=bool) # [True, True, True, etc.] of len(x[0])

    for i in range(x.shape[1]):
        if not retain[i]: # since it is already removed. 
            continue
        for j in range(i+1, x.shape[1]):
            if abs(corr_matrix[i, j]) > threshold:
                retain[j] = False

    x_filtered = x[:, retain]
    feature_names_filtered = np.array(feature_names)[retain]
    return x_filtered, feature_names_filtered, retain

def normalisetransform(x):
    scalerobject = StandardScaler()
    x_normalised = scalerobject.fit_transform(x)
    return x_normalised, scalerobject

# for the above, vf, retain, and scalerobject are also returned so that they can be used on the test or validation data

def mann_whitney_test(x, y):
    group1 = x[y == 0] # patients where non pcr
    group2 = x[y == 1] # patients where pcr

    # SelectKBest requires there to be a function that returns scores and pvalues
    scores = np.empty(x.shape[1]) # number of features
    pvalues = np.empty(x.shape[1])

    for feature_num in range(x.shape[1]):
        ustat, pvalue = mannwhitneyu(group1[:, feature_num], group2[:, feature_num])
        scores[feature_num] = abs(ustat - (len(group1)*len(group2))/2)
        # quick description of how the score works: a feature is compared against all patients in the OTHER group. e.g. a feature in pcr patient is compared to the same feature in all the non pcr patients
        # hence len(group1)*len(group2). 1/2 because if there is no correlation, then the score would be near 0. this is because the two groups would overlap randomly, and only about half of the comparisons would be saying "yes" to the feature 
        # being higher than the other (which is the purpose of the mannwhitneyu test)
        pvalues[feature_num] = pvalue

    return scores, pvalues

def selectkbestfilter(x, y, feature_names, k: int=5):
    selector = SelectKBest(mann_whitney_test, k=k) # Zhang et al
    x_filtered = selector.fit_transform(x, y)
    feature_names_filtered = np.array(feature_names)[selector.get_support()]
    return x_filtered, feature_names_filtered, selector

def filter_test_data(x, vf_object, retain_matrix, selector_object, scaler_object): #the following must be done in the same order as it was done in the training data
    x_filtered = vf_object.transform(x)
    x_filtered = x_filtered[:, retain_matrix]
    x_filtered = selector_object.transform(x_filtered)
    x_filtered = scaler_object.transform(x_filtered)
    return x_filtered

def filter_train_data(x, y, feature_names, k):
    x_filtered, feature_names_filtered, vf = variancefilter(x, feature_names)
    x_filtered, feature_names_filtered, retain = pearsonfilter(x_filtered, feature_names_filtered)
    x_filtered, feature_names_filtered, selector = selectkbestfilter(x_filtered, y, feature_names_filtered, k=k)
    x_filtered, scalerobject = normalisetransform(x_filtered)
    return x_filtered, feature_names_filtered, vf, retain, selector, scalerobject # feed vf, retain, scalerobject directly into filter_test_data

def n4_correction(image: sitk.Image) -> sitk.Image: # image being a simple itk readimage object
    image = sitk.Cast(image, sitk.sitkFloat32)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    mask = sitk.OtsuThreshold(image, 0, 1, 200)
    corrected_image = corrector.Execute(image, mask)
    return corrected_image

def resample(image: sitk.Image, is_mask: bool=False, new_spacing: tuple=(1.0, 1.0, 1.0)) -> sitk.Image: # image (or mask) being simple itk readimage object
    original_size = image.GetSize()
    original_spacing = image.GetSpacing()

    resampler = sitk.ResampleImageFilter()
    resampled_size = [int(round(size * spacing / new_spacing_value)) for size, spacing, new_spacing_value in zip(original_size, original_spacing, new_spacing)]

    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(resampled_size)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetTransform(sitk.Transform())

    if is_mask:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor) # the reason for using this is in the sitk resampleimagefilter documentation
        resampler.SetOutputPixelType(sitk.sitkUInt8) # binary ints
    else:
        resampler.SetInterpolator(sitk.sitkLinear) # this should be the default for the sitk interpolator, but just in case
        resampler.SetOutputPixelType(sitk.sitkFloat32)

    return resampler.Execute(image)

def z_score_image_normalise(image: sitk.Image, mean, std) -> sitk.Image: 
    if std == 0:
        raise ValueError("std cannot be 0")
    image_values = sitk.Cast(image, sitk.sitkFloat32)
    normalised_image = (image_values - float(mean))/float(std)
    return normalised_image

def spatial_preprocess(image: sitk.Image, is_mask: bool=False) -> sitk.Image:
    if not is_mask:
        corrected_image = n4_correction(image)
        resampled_image = resample(corrected_image)
    else: 
        resampled_image = resample(image, is_mask=True)
    return resampled_image

def data_preprocess(image: sitk.Image, mean, std) -> sitk.Image:
    corrected_image = spatial_preprocess(image)
    preprocessed_image = z_score_image_normalise(corrected_image, mean, std)
    return preprocessed_image

def calculate_sequence_statistics(phase_paths: list[Path]): # needed to maintain a lower memory demand... specifically, this is needed for z_score_image_normalise
    count = 0
    sum = 0.0
    sum_sq = 0.0 # for sum of squares
    for path in phase_paths:
        image = read_nifti(path)
        image = spatial_preprocess(image)
        all_pixels = sitk.GetArrayViewFromImage(image).ravel()
        count += all_pixels.size
        sum += all_pixels.sum(dtype=np.float64)
        sum_sq += (all_pixels * all_pixels).sum(dtype=np.float64)
        del all_pixels
        del image
    mean = sum/count
    std = np.sqrt(max((sum_sq/count - mean**2), 0.0)) # getting the max between variance and 0. 
    return mean, std

def phase_number(path, comp): #comp for compressed files. because .nii.gz
    suffix = ".nii.gz" if comp else ".nii"
    stem = path.name.removesuffix(suffix)
    return int(stem.rsplit("_", 1)[-1])

def get_patient_id(path):
    return path.name.removesuffix("_data")

def read_nifti(path: Path): #this is needed currently because I am using compressed files. 
    try:
        return sitk.ReadImage(str(path)) 
    except RuntimeError as error:
        if (not path.name.lower().endswith(".nii.gz") or "nifti_image_load failed" not in str(error)):
            raise # so that if the issue is with the image rather than it being compressed, then it raises error

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".nii", delete=False) as temp_file:
                temp_path = Path(temp_file.name)
                with gzip.open(path, "rb") as compressed_file:
                    shutil.copyfileobj(compressed_file, temp_file, length=1024*1024)

            return sitk.ReadImage(str(temp_path))
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True) #deletes the temporary .nii file
                # missing_ok=True just says to not raise error if the file is already gone
                # happens in finally so it happens whether sitk.ReadImge() works not throws error

def process_one_patient(job_params):
    patient, pcr, acquisition_times, comb_list, num_phases, preprocess, s_phase, comp = job_params
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1) # setting sitk to use 1 CPU thread. good for parallel work, which I am attempting to do
    extractor = featureextractor.RadiomicsFeatureExtractor()
    statrad = StaticRadiomics(extractor)
    multirad = MultiphaseRadiomics()
    timeseriesrad = TimeSeriesRadiomics(multirad)
    engineeredrad = EngineeredTempRadiomics(multirad)
    feature_objects = []

    if "S" in comb_list:
        feature_objects.append(statrad)
    if "M" in comb_list:
        feature_objects.append(multirad)
        if "S" in comb_list:
            feature_objects.remove(statrad)
    if "E" in comb_list:
        feature_objects.append(engineeredrad)
    if "T" in comb_list:
        feature_objects.append(timeseriesrad)

    patient_id = get_patient_id(patient) # example output would be "NACT_01"

    if "E" in comb_list:
        # the following is needed to exclude the patients without acquisition times from the ENTIRE dataset so E can be used.
        if pd.isna(acquisition_times):
            return
        time_res = ast.literal_eval(acquisition_times)
        engineeredrad.apply_time_res(time_res)

    phase_paths = sorted(patient.glob(f"{patient_id}_*.nii.gz"), key=lambda path: phase_number(path, comp)) # ensures that they are sorted based on phase
    mask = read_nifti(patient / 'mask.nii.gz')
    if len(phase_paths) != num_phases:
        return
    if preprocess:
        mean, std = calculate_sequence_statistics(phase_paths=phase_paths)
        mask = spatial_preprocess(mask)

    #for phase_path in phase_paths:
    #    images[str(phase_number(phase_path, comp))] = read_nifti(phase_path)

    if "M" in comb_list or "E" in comb_list or "T" in comb_list: # since E and T depend on M extracting (for the time series table)
        features = defaultdict()

        for i, path in enumerate(phase_paths): # this loop is equivalent to an "extract" method of the M, E, or T phase.
            image = data_preprocess(read_nifti(path), mean, std) if preprocess else read_nifti(path)
            one_features = statrad.extract(image, mask)
            del image # saving space!
            features[i] = one_features
        #shape: features = {0: { }, 1: { }, 2: { }, etc.}

        multirad.apply_features(features=features) # pushes features into M object, also necessary for E and T as they both pass in the M object.

    if "S" in comb_list and "M" not in comb_list: #extracts the single phase radiomics
        static_image = data_preprocess(read_nifti(phase_paths[s_phase]), mean, std) if preprocess else read_nifti(phase_paths[s_phase])
        statrad.extract(static_image, mask) #patient["phase1"] as placeholder logic for grabbing the decided phase.
        del static_image

    del mask

    patient_vector = []
    total_feature_names = []
    for feature_object in feature_objects:
        vector, names = feature_object.get_feature_vector()
        patient_vector.extend(vector)
        total_feature_names.extend(names)

    return patient_id, patient_vector, pcr, total_feature_names


def build_feature_table(dataset_name: str, num_phases: int, static_phase: int, datapath: Path, clinpath: Path, comb: str, preprocess: bool, comp: bool=False, num_workers: int=1): # clinroot is the path to the sheet that contains all the clinical data, including pcr. dataset is the dataset name e.g. NACT for the NACT pilot
    comb_list = comb.split('_')
    s_phase = static_phase
    x = []
    y = []
    feature_names = None
    patient_ids = []
    # this function needs to pull the data, and save it into something that can plug into the featurevectors.py classes.
    # this means that patient: {'images': all phase images {"phase_0": image_0, etc etc}, 'mask': mask image, 'pcr': 0 or 1, }
    # each image and mask must be a simple itk Image object
    clinical_information = pd.read_excel(clinpath, index_col=0)
    patient_paths = [patient for patient in datapath.glob(f"{dataset_name}_*")]
    jobs = []
    for patient in patient_paths:
        patient_id = get_patient_id(patient)
        pcr = clinical_information.loc[patient_id, "pcr"]
        acquisition_times = clinical_information.loc[patient_id, "acquisition_times"]
        jobs.append((patient, pcr, acquisition_times, comb_list, num_phases, preprocess, s_phase, comp))

    if num_workers < 1:
        raise ValueError("num_workers must be at least 1")
    if num_workers == 1:
        results = [process_one_patient(job_params) for job_params in jobs]
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            results = list(pool.map(process_one_patient, jobs))

    for result in results:
        if result is None:
            continue

        patient_id, patient_vector, pcr, total_feature_names = result

        if feature_names is None:   
            feature_names = total_feature_names
        else:
            assert feature_names == total_feature_names, "There are missing features"

        x.append(patient_vector) #patient_vector is a row, so this results in 2D array as wanted. 
        y.append(pcr)
        patient_ids.append(patient_id)

    return np.array(x, dtype=np.float32), np.array(y, dtype=np.float32), feature_names, patient_ids

