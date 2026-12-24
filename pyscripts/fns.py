# This script is for data preparation. It includes the entire feature table creation, as well as the feature selection pipeline.

import numpy as np
from collections import defaultdict
from radiomics import featureextractor
import SimpleITK as sitk
from pathlib import Path
from typing import Dict, Tuple
from featurevectors import StaticRadiomics, MultiphaseRadiomics, TimeSeriesRadiomics, EngineeredTempRadiomics, ConvDynamics, ClinicalBaseline, DeepStaticRadiomics
from sklearn.feature_selection import VarianceThreshold, SelectKBest
from scipy.stats import mannwhitneyu, norm
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from functools import partial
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
        #corrected_image = n4_correction(image)
        #resampled_image = resample(corrected_image)
        resampled_image = resample(image)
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

def process_one_patient(job_params, use_feature_cache, cache_dir_parent, save_cache):
    patient, pcr, acquisition_times, comb_list, num_phases, preprocess, s_phase, comp, clinical_information = job_params

    patient_id = get_patient_id(patient) # example output would be "NACT_01"
    patient_cache_dir = cache_dir_parent / patient_id

    if "S" in comb_list and "M" in comb_list:
        comb_list.remove("S")

    #cache_ok = use_feature_cache and cache_dir_parent.exists() and patient_id in cache_dir_parent.glob('*')
    feature_dict = defaultdict()
    if use_feature_cache:
        for comb_item in comb_list:
            cache_path = patient_cache_dir / f"{comb_item}.npz"
            if cache_path.is_file():
                with np.load(cache_path) as file:
                    feature_dict[comb_item] = (file["values"], file["names"].tolist())

    missing_comb_items = [item for item in comb_list if item not in list(feature_dict.keys())]
    m_cache_path = patient_cache_dir / "M.npz"
    m_cached = use_feature_cache and m_cache_path.is_file()
    needs_images = any(item not in ("E", "T") or not m_cached for item in missing_comb_items) # not all runs need to preprocess or load images

    feature_objects = []
    if missing_comb_items:
        if needs_images:
            sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1) # setting sitk to use 1 CPU thread. good for parallel work, which I am attempting to do
            extractor = featureextractor.RadiomicsFeatureExtractor(binWidth=0.075)
            phase_paths = sorted(patient.glob(f"{patient_id}_*.nii.gz"), key=lambda path: phase_number(path, comp)) # ensures that they are sorted based on phase
            mask = read_nifti(patient / 'mask.nii.gz')

            if len(phase_paths) != num_phases:
                return
            if preprocess:
                mean, std = calculate_sequence_statistics(phase_paths=phase_paths)
                mask = spatial_preprocess(mask, is_mask=True)

            #for phase_path in phase_paths:
            #    images[str(phase_number(phase_path, comp))] = read_nifti(phase_path)

        multirad = None
        for comb_item in missing_comb_items:

            if comb_item == "C":
                clinicalbaseline = ClinicalBaseline(clinical_information, extractor)
                clinicalbaseline.extract(patient_id, mask)
                feature_objects.append(clinicalbaseline)

            elif comb_item in ("M", "E", "T"):
                if comb_item == "E" and pd.isna(acquisition_times):
                    return

                if multirad is None:
                    multirad = MultiphaseRadiomics()
                    
                    if m_cached:
                        multirad.load_from_cache(m_cache_path)
                    else:
                        statrad = StaticRadiomics(extractor)
                        for i, path in enumerate(phase_paths):
                            image = data_preprocess(read_nifti(path), mean, std) if preprocess else read_nifti(path)
                            multirad.extract_features(image, mask, i, statrad)
                            del image # saving space!
                        #shape: features = {0: { }, 1: { }, 2: { }, etc.}

                if comb_item == "M":
                    feature_objects.append(multirad)

                elif comb_item == "E":
                    engineeredrad = EngineeredTempRadiomics(multirad)
                    engineeredrad.apply_time_res(ast.literal_eval(acquisition_times))
                    feature_objects.append(engineeredrad)

                elif comb_item == "T":
                    timeseriesrad = TimeSeriesRadiomics(multirad)
                    feature_objects.append(timeseriesrad)

            elif comb_item == "DM": # same process as "M"
                deepstat = DeepStaticRadiomics()
                deepmultirad = MultiphaseRadiomics()
                for i, path in enumerate(phase_paths):
                    image = data_preprocess(read_nifti(path), mean, std) if preprocess else read_nifti(path)
                    deepstat.apply_id_and_phase(patient_id, i)
                    deepmultirad.extract_features(image, mask, i, deepstat)
                    del image
                feature_objects.append(deepmultirad)

            elif comb_item == "P":
                conventionaldyn = ConvDynamics()
                time_res = ast.literal_eval(acquisition_times)
                conventionaldyn.apply_time_res(time_res)

                for i, path in enumerate(phase_paths):
                    image = data_preprocess(read_nifti(path), mean, std) if preprocess else read_nifti(path)
                    conventionaldyn.extract_features(image, mask, i)
                    del image
                feature_objects.append(conventionaldyn)

            elif comb_item == "S": #extracts the single phase radiomics
                statrad = StaticRadiomics(extractor)
                static_image = data_preprocess(read_nifti(phase_paths[s_phase]), mean, std) if preprocess else read_nifti(phase_paths[s_phase])
                statrad.extract(static_image, mask) #patient["phase1"] as placeholder logic for grabbing the decided phase.
                feature_objects.append(statrad)
                del static_image

            elif comb_item == "DR":
                deepstat = DeepStaticRadiomics()
                static_image = data_preprocess(read_nifti(phase_paths[s_phase]), mean, std) if preprocess else read_nifti(phase_paths[s_phase])
                resultpath = str(Path("pysera_output"))
                deepstat.apply_id_and_phase(patient_id=patient_id, phase=s_phase)
                deepstat.extract(static_image, mask, resultpath=resultpath)
                feature_objects.append(deepstat)
                del static_image

        if needs_images:
            del mask

    patient_vector = []
    total_feature_names = []
    for feature_object in feature_objects:
        vector, names = feature_object.get_feature_vector()
        code = feature_object.give_code()
        feature_dict[code] = (vector, names)
        if save_cache:
            patient_cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(patient_cache_dir / f"{code}.npz", values = np.array(vector), names = np.array(names, dtype=str))

    for comb_item in comb_list:
        vector, names = feature_dict[comb_item]
        patient_vector.extend(vector)
        total_feature_names.extend(names)

    return patient_id, patient_vector, pcr, total_feature_names

def build_patient_cohort(datapath: Path, checks: Tuple[str,...]=("phase_nums", "acquisition_times", "pcr_values"), expected_num_phases: int=6, dataset_name: str=None): # need this to built a cohort that is acceptable across feature combinations
    if Path(datapath).suffix.lower() == ".csv":
        clinical_information = pd.read_csv(datapath, index_col=0)
    else:
        clinical_information = pd.read_excel(datapath, index_col=0) # using this

    checks = {check.lower().replace(" ", "_") for check in checks} # usability
    if checks - {"phase_nums", "acquisition_times", "pcr_values", "clinical_features"}:
        raise ValueError("unknown cohort check")
    if expected_num_phases < 2:
        raise ValueError("need at least two phases")
    if dataset_name is not None:
        ids = clinical_information.index.astype(str).str.upper()
        clinical_information = clinical_information[ids.str.startswith(dataset_name.upper() + "_")]
    if clinical_information.index.has_duplicates or clinical_information.index.hasnans:
        raise ValueError("missing or duplicate patient ID")

    phase_column = "num_phases"
    valid_patient_ids = []
    report = []
    for patient_id, row in clinical_information.iterrows():
        reasons = []
        if "pcr_values" in checks and pd.to_numeric(row["pcr"], errors="coerce") not in (0, 1):
            reasons.append("missing_or_invalid_pcr")
        if "clinical_features" in checks:
            required_clinical_features = ("age", "hr", "her2")
            missing_features = [
                feature for feature in required_clinical_features
                if feature not in clinical_information.columns or pd.isna(row[feature])
            ]
            if missing_features:
                reasons.append("missing_clinical_" + "_and_".join(missing_features))
        if "phase_nums" in checks and pd.to_numeric(row[phase_column], errors="coerce") != expected_num_phases:
            reasons.append(f"expected_{expected_num_phases}_phases")
        if "acquisition_times" in checks:
            try:
                # The workbook stores the list of times as text.
                times = np.asarray(ast.literal_eval(row["acquisition_times"]), dtype=float)
                if times.shape != (expected_num_phases,) or not np.isfinite(times).all():
                    reasons.append("wrong_number_or_nonfinite_times")
                elif times[0] != 0 or not np.all(np.diff(times) > 0):
                    reasons.append("times_must_start_at_zero_and_increase")
            except (TypeError, ValueError, SyntaxError): # any error
                reasons.append("missing_or_invalid_acquisition_times")

        folder = f"{patient_id}_data"  # selected_patients expects folder names
        eligible = not reasons
        if eligible:
            valid_patient_ids.append(folder)
        report.append((patient_id, folder, eligible, "; ".join(reasons)))

    excluded_report = pd.DataFrame(report, columns=["patient_id", "patient_folder", "eligible", "exclusion_reason"])
    return valid_patient_ids, excluded_report # valid_patient_ids is a list of valid patient folder names. 


def build_feature_table(dataset_name: str, num_phases: int, static_phase: int, datapath: Path, clinpath: Path, comb: str, preprocess: bool, comp: bool=False, num_workers: int=1, selected_patients: list[str]=None, use_feature_cache: bool=True, cache_dir_parent: Path=Path(__file__).resolve().parent / "feature_cache", save_cache: bool=False): # clinroot is the path to the sheet that contains all the clinical data, including pcr. dataset is the dataset name e.g. NACT for the NACT pilot
    comb_list = comb.split('_')
    data_root = Path(datapath).resolve()
    s_phase = static_phase
    x = []
    y = []
    feature_names = None
    patient_ids = []
    # this function needs to pull the data, and save it into something that can plug into the featurevectors.py classes.
    # this means that patient: {'images': all phase images {"phase_0": image_0, etc etc}, 'mask': mask image, 'pcr': 0 or 1, }
    # each image and mask must be a simple itk Image object
    clinical_information = pd.read_excel(clinpath, index_col=0)
    if selected_patients is None:
        patient_paths = [patient for patient in datapath.glob(f"{dataset_name}_*")]
    else:
        patient_paths = [data_root / patient for patient in selected_patients] # selected_patients must be a list containing strings that associate to a patient folder
        invalid = [path for path in patient_paths if not path.is_dir()]
        if invalid:
            raise ValueError("selected_patients contain invalid dir")
    jobs = []
    for patient in patient_paths:
        patient_id = get_patient_id(patient)
        pcr = clinical_information.loc[patient_id, "pcr"]
        acquisition_times = clinical_information.loc[patient_id, "acquisition_times"]
        jobs.append((patient, pcr, acquisition_times, comb_list, num_phases, preprocess, s_phase, comp, clinical_information))

    if num_workers < 1:
        raise ValueError("num_workers must be at least 1")
    if num_workers == 1:
        results = [process_one_patient(job_params, use_feature_cache, cache_dir_parent, save_cache) for job_params in jobs]
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            worker = partial(
                process_one_patient,
                use_feature_cache=use_feature_cache,
                cache_dir_parent=cache_dir_parent,
                save_cache=save_cache
            )
            results = list(pool.map(worker, jobs))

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

    if not x:
        raise ValueError("No eligible patients produced a feature vector.")

    x_output = np.array(x, dtype=np.float32)
    y_output = np.array(y, dtype=np.float32)
    # len(y_output) is the number of patients
    # len(x_output[0]) is the number of features
    return x_output, y_output, feature_names, patient_ids, len(y_output), len(x_output[0])

def crash_test_summary(x, y, feature_names, patient_ids, comb_list, expected_features: int | None = None):
    if x.ndim != 2:
        raise ValueError(f"Expected a 2D feature table, got shape {x.shape}")

    n_patients, n_features = x.shape # shape comes out as rows x columns
    if n_patients == 0 or n_features == 0:
        raise ValueError(f"Empty feature table: {x.shape}")
    if not (n_patients == len(patient_ids) == len(y)):
        raise ValueError(f"{n_patients} rows, {len(patient_ids)} patient IDs, {len(y)} labels") # since these need to all match. duh. 
    if n_features != len(feature_names):
        raise ValueError(f"{n_features} columns but {len(feature_names)} feature names")

    seen = set()
    duplicates = set()
    for name in feature_names:
        if name in seen:
            duplicates.add(name)
        seen.add(name)

    bad_cells = np.argwhere(~np.isfinite(x)) # gives indices where x cell is NOT finite
    return {
        "group": comb_list,
        "patient_ids": patient_ids,
        "patient_ids_unique": len(set(patient_ids)) == n_patients,
        "labels_valid": bool(np.isin(y, [0, 1]).all()), # check that pCR values are in between 0 and 1
        "x shape": x.shape,
        "expected_features": expected_features,
        "feature_count_matches": None if expected_features is None else n_features == expected_features,
        "duplicate_feature_names": sorted(duplicates),
        "blank_feature_names": sum(not name.strip() for name in feature_names),
        "nan_count": int(np.isnan(x).sum()),
        "infinite_count": int(np.isinf(x).sum()),
        "nonfinite_examples": [(patient_ids[row], feature_names[col], float(x[row, col])) for row, col in bad_cells[:5]],
        "preview_patient": patient_ids[0],
        "feature_preview": list(zip(feature_names[:5], x[0, :5].tolist())),
    }
    

def run_crash_test(dataset_name: str, num_phases: int, static_phase: int, datapath: Path, clinpath: Path, comb: str, preprocess: bool, comp: bool=False, num_workers: int=1, expected_features=None, selected_patients: list[str]=None):
    x, y, feature_names, returned_patient_ids, n_patients, n_features = build_feature_table(dataset_name, num_phases, static_phase, datapath, clinpath, comb, preprocess, comp, num_workers, selected_patients)
    selected_patient_ids = [patient.removesuffix("_data") for patient in selected_patients]
    summary = crash_test_summary(x, y, feature_names, returned_patient_ids, comb, expected_features=expected_features)
    return x, y, feature_names, selected_patient_ids, returned_patient_ids, summary


def match_predictions(base: pd.DataFrame, extended: pd.DataFrame):
    #Put both prediction tables in patient ID order before comparing scores.
    for table in (base, extended):
        if table["patient_id"].isna().any() or table["patient_id"].duplicated().any():
            raise ValueError("missing or repeated patient ID")
        if not table["pcr"].isin([0, 1]).all() or table["pcr"].nunique() != 2:
            raise ValueError("need binary pCR labels with both classes present")
        if not table["probability"].between(0, 1).fillna(False).all():
            raise ValueError("probabilities must be finite and between 0 and 1")

    base = base.set_index("patient_id").sort_index()
    extended = extended.set_index("patient_id").sort_index()
    if not base.index.equals(extended.index):
        raise ValueError("models predicted different patients")
    if not (base["pcr"] == extended["pcr"]).all():
        raise ValueError("pCR labels differ for the same patient")
    if "fold" in base or "fold" in extended:
        if "fold" not in base or "fold" not in extended:
            raise ValueError("only one table has outer fold numbers")
        if base["fold"].isna().any() or extended["fold"].isna().any() or not (base["fold"] == extended["fold"]).all():
            raise ValueError("missing or different outer folds for the same patient")
    return base["pcr"].to_numpy(), base["probability"].to_numpy(), extended["probability"].to_numpy()


def paired_delong(y, base_scores, extended_scores):
    #Two-sided paired DeLong p-value for aligned patient predictions.
    def pair_scores(scores):
        positive = scores[y == 1][:, None] # one row per pCR patient
        negative = scores[y == 0] # one column per non-pCR patient
        return (positive > negative) + 0.5 * (positive == negative)

    difference = pair_scores(extended_scores) - pair_scores(base_scores)
    n_positive, n_negative = difference.shape
    if min(n_positive, n_negative) < 2:
        raise ValueError("DeLong needs at least two patients in each class")
    positive_diffs = difference.mean(axis=1)
    negative_diffs = difference.mean(axis=0)
    variance = positive_diffs.var(ddof=1) / n_positive + negative_diffs.var(ddof=1) / n_negative
    delta_auc = difference.mean()
    if variance == 0:
        return 1.0 if delta_auc == 0 else np.nan  # no estimable standard error
    return float(2 * norm.sf(abs(delta_auc) / np.sqrt(variance)))


def bootstrap_delta_auc_ci(y, base_scores, extended_scores, n_bootstrap=2000, random_state=42):
    #95% percentile interval for the AUC difference with predictions held fixed.
    if n_bootstrap < 2:
        raise ValueError("need at least two bootstrap samples")
    rng = np.random.default_rng(random_state)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    deltas = []
    for i in range(n_bootstrap):
        # Use the same sampled patients for both models. Keep both classes represented.
        indices = np.concatenate([rng.choice(positive, len(positive)), rng.choice(negative, len(negative))])
        base_auc = roc_auc_score(y[indices], base_scores[indices])
        extended_auc = roc_auc_score(y[indices], extended_scores[indices])
        deltas.append(extended_auc - base_auc)
    return tuple(np.percentile(deltas, [2.5, 97.5]))

def holm_adjust(p_values):
    #Adjust a family of raw p-values and return them in their original order.
    p_values = np.asarray(p_values, dtype=float)
    if p_values.ndim != 1 or not np.all((p_values >= 0) & (p_values <= 1)):
        raise ValueError("expected a list of p-values between 0 and 1")
    adjusted = np.empty(len(p_values))
    previous = 0.0
    for rank, index in enumerate(np.argsort(p_values)):
        scaled = p_values[index] * (len(p_values) - rank)
        previous = min(1.0, max(previous, scaled))
        adjusted[index] = previous
    return adjusted


def run_statistical_test(base: pd.DataFrame, extended: pd.DataFrame, n_bootstrap=2000, random_state=42):
    #Compare two models on the same patients. Positive delta favours extended.
    y, base_scores, extended_scores = match_predictions(base, extended)
    base_auc = roc_auc_score(y, base_scores)
    extended_auc = roc_auc_score(y, extended_scores)
    p_value = paired_delong(y, base_scores, extended_scores)
    ci = bootstrap_delta_auc_ci(y, base_scores, extended_scores, n_bootstrap, random_state)
    return {"n_patients": len(y), "base_auc": base_auc, "extended_auc": extended_auc,
            "delta_auc": extended_auc - base_auc, "delta_auc_ci95": ci, "delong_p": p_value}
