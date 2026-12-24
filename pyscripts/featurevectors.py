from __future__ import annotations
import scipy.stats
import numpy as np
from collections import defaultdict
import pycatch22
import pysera
import pandas as pd
import SimpleITK as sitk
from pathlib import Path
from scipy.optimize import least_squares
from sepal.dce_fit import EnhToConcSPGR
from sepal.pk_models import Tofts # starting model for now

def run_image_geometry_checks(image, mask):
    if image.GetSize() != mask.GetSize(): # these need to be exact
        raise ValueError(f"image and mask sizes do not match: {image.GetSize()} vs {mask.GetSize()}")
    if not np.allclose(image.GetSpacing(), mask.GetSpacing(), rtol=1e-5, atol=1e-6):
        raise ValueError(f"image and mask spacings do not match: {image.GetSpacing()} vs {mask.GetSpacing()}")
    if not np.allclose(image.GetOrigin(), mask.GetOrigin(), rtol=1e-5, atol=1e-4):
        raise ValueError(f"image and mask origins do not match: {image.GetOrigin()} vs {mask.GetOrigin()}")
    if not np.allclose(image.GetDirection(), mask.GetDirection(), rtol=1e-5, atol=1e-6):
        raise ValueError(f"image and mask directions do not match: {image.GetDirection()} vs {mask.GetDirection()}")

class ClinicalBaseline:
    def give_code(self) -> str:
        return "C"

    def __init__(self, workbook: pd.DataFrame, extractor):
        self.workbook = workbook
        self.extractor = extractor
        self.features = defaultdict()
    def extract(self, patient_id, mask, features: list[str] = ['age', 'hr', 'her2', 'baseline diameter']):
        # baseline diameter, for now, will be the Maximum3DDiameter taken from pyradiomics (and is not equivalent to a diameter measured by a radiologist)
        self.feature_names = []
        for feature in features:   
            if feature == 'baseline diameter':
                continue
            feature_value = self.workbook.loc[patient_id, feature]
            if pd.isna(feature_value):
                raise ValueError("missing a clinical feature")
            self.features[feature] = feature_value
        if 'baseline diameter' in features:
            results = self.extractor.execute(mask, mask)
            self.features['baseline diameter'] = float(results['original_shape_Maximum3DDiameter'])
        return self.features
    def get_feature_vector(self):
        return list(self.get_features().values()), list(self.get_features().keys())
    def get_features(self):
        if self.features is not None:
            return self.features

class StaticRadiomics:
    def give_code(self) -> str:
        return "S"

    def __init__(self, extractor):
        self.extractor = extractor
        self.features = None
    def extract(self, image, mask):
        # geometry checks
        run_image_geometry_checks(image, mask)
        self.features = self.extractor.execute(image, mask)
        self.features = {fname: float(value) for fname, value in self.features.items() if not fname.startswith("diagnostics_")}
        return self.features
    def get_feature_vector(self):
        return list(self.get_features().values()), list(self.get_features().keys())
    def get_features(self): # so they don't need to extract features over and over
        if self.features is not None:
            return self.features


class MultiphaseRadiomics: # if using S + M then use only M
    # reminder that this class works using a deep static radiomics as well. if that is passed instead, this is DM rather than M
    def __init__(self):
        self.features = defaultdict()
        self._code = "M"

    def load_from_cache(self, cache_path):
        with np.load(cache_path) as file:
            values = file["values"]
            names = file["names"].tolist()

        for name, value in zip(names, values):
            phase, feature_name = name.split("_", 1)
            phase = int(phase)
            if phase not in self.features:
                self.features[phase] = defaultdict()

            self.features[phase][feature_name] = float(value)


    def give_code(self) -> str:
        return self._code

    def extract_features(self, image, mask, index, statrad):
        run_image_geometry_checks(image, mask)
        self.features[index] = statrad.extract(image, mask)
        self._code = "DM" if isinstance(statrad, DeepStaticRadiomics) else "M"

    def get_feature_vector(self):
        output = []
        phase_names = list(self.features.keys())
        feature_names = list(self.features[phase_names[0]].keys())
        multiphase_feature_names = []
        for phase_name in phase_names:
            phase_features = self.features[phase_name]
            output.extend(phase_features[n] for n in feature_names)
            for feature_name in feature_names:
                multiphase_feature_names.append(f"{phase_name}_{feature_name}")
        #shape: output = [f, f, f, f, f, f, f, etc.]
        assert list(phase_features.keys()) == feature_names
        return np.array(output, dtype=np.float32), multiphase_feature_names
            
    def create_time_series_table(self): 
        # this should have shape: Row (different features) Column (features from diff time phases)
        features = self.get_features() # this being a dictionary with shape features = {0: { }, 1: { }, 2: { }, etc.}
        phase_names = list(features.keys())
        feature_names = list(features[phase_names[0]].keys())

        feature_names = [name for name in feature_names if not name.startswith("original_shape_")] # shape will likely not change much across the time series. However, check this statistically. only impacts E and T

        output_table = []
        for phase_name in phase_names:
            phase_features = features[phase_name] #reminder this is a dict
            row = [phase_features[n] for n in feature_names] #row containing values from one time phase
            output_table.append(row)
        #output_table is now of shape Column(features from 1 time phase) Row (diff time phases)
        output_table = np.array(output_table).T #shape Row(different features) Column (features from diff time phases)
        return output_table, feature_names

    def get_features(self):
        if self.features is not None:
            return self.features
        else:
            raise ValueError("no features here")


class TimeSeriesRadiomics: # Note: the point of calling multi_pr is so that features can be extracted once per data, rather than for M, E, and T separately
    def give_code(self) -> str:
        return "T"

    def __init__(self, multi_pr: MultiphaseRadiomics):
        '''Input of catch22 would be 1 radiomic feature across all time phases e.g. [R@TP1, R@TP2, R@TP3, R@TP4, etc.]. Do it across all radiomic features. This should be similar to when doing E: create a table per patient, and iterate through the entire thing (but for E it creates m and b).
        Feature selection and filtering must be done within the training loop (since otherwise there would be 1000s of features in one patient's feature vector)
        Output of catch22 is a dict, similar to that of pyradiomics
        Catch22 has been used for other things like fMRI before as well. Get these papers.'''
        self.multi_pr = multi_pr

    def get_feature_vector(self):

        ts_table, feature_names = self.multi_pr.create_time_series_table() #multi_pr must have extracted before this
        feature_vector = []
        for i in ts_table: #iterate through the rows
            feature_vector_component = pycatch22.catch22_all(i) #outputs a dictionary {'names': [], 'values': []}
            feature_vector.extend(feature_vector_component["values"])
        timeseries_feature_names = []
        for feature_name in feature_names:
            timeseries_feature_names.extend([f"{feature_name}_feature1", f"{feature_name}_feature2", f"{feature_name}_feature3", f"{feature_name}_feature4", f"{feature_name}_feature5", f"{feature_name}_feature6", f"{feature_name}_feature7", f"{feature_name}_feature8", f"{feature_name}_feature9", f"{feature_name}_feature10", f"{feature_name}_feature11", f"{feature_name}_feature12", f"{feature_name}_feature13", f"{feature_name}_feature14", f"{feature_name}_feature15", f"{feature_name}_feature16", f"{feature_name}_feature17", f"{feature_name}_feature18", f"{feature_name}_feature19", f"{feature_name}_feature20", f"{feature_name}_feature21", f"{feature_name}_feature22"])
        return feature_vector, timeseries_feature_names

    
class EngineeredTempRadiomics:
    def give_code(self) -> str:
        return "E"

    def __init__(self, multi_pr: MultiphaseRadiomics, time_res: list=None):
        self.multi_pr = multi_pr
        self.time_res = time_res
    def get_feature_vector(self):
        if self.time_res is None:
            raise ValueError("time_res not provided")
        ts_table, feature_names = self.multi_pr.create_time_series_table()
        feature_vector = []
        for i in ts_table: # i would be the y value, time_res as x value
            result = scipy.stats.linregress(self.time_res, i)
            feature_vector.extend([result.slope, result.intercept])
        engineered_feature_names = []
        for feature_name in feature_names:
            engineered_feature_names.extend([f"{feature_name}_slope", f"{feature_name}_intercept"])
        feature_vector = np.array(feature_vector, dtype=np.float32)
        return feature_vector, engineered_feature_names
    def apply_time_res(self, tr):
        self.time_res = np.asarray(tr, dtype=float)
    

#P excluding PK unless enough temporal resolution
class ConvDynamics:
    def give_code(self) -> str:
        return "P"

    def __init__(self):
        self.time_res = None
        self.features = defaultdict()
        self.phase_signals = defaultdict()
        #time_res is list of times [1, 3, 5]s

    def extract_features(self, image, mask, index: int):
        # SQ features: time to peak, wash-in rate, initial rate of enhacement, signal enhancement ratio, post-peak washout slope, late enhancement ratio, initial area under the enhancement curve, curve class: plateau, washout, 
        # PK likely needs a few things. focus on SQ first.
        run_image_geometry_checks(image, mask)
        image_matrix = sitk.GetArrayFromImage(image)
        tumour_mask = sitk.GetArrayFromImage(mask) == 1
        self.phase_signals[index] = image_matrix[tumour_mask].astype(np.float32) # this makes it 1D vector (from the 3D)
        del image_matrix

    def apply_time_res(self, tr):
        self.time_res = np.asarray(tr, dtype=float)

    def get_feature_vector(self, early_time: float, late_time: float, auc_end: float, baseline_threshold: float = 0.0, ser_threshold: float = 1e-6):

        if self.time_res is None: # need acquisition times
            raise ValueError("time_res not provided")

        time_res = np.array(self.time_res, dtype=float) # this will allow for indexing later

        # get phase indices in numerical order: e.g. [0, 1, 2, 3, 4, 5]
        phase_names = sorted(self.phase_signals.keys()) # sorted function just in case

        # Require the precontrast phase and at least one postcontrast phase.
        if len(phase_names) < 2 or phase_names[0] != 0:
            raise ValueError("Need precontrast phase 0 and postcontrast phases")
        if time_res.ndim != 1 or len(time_res) != len(phase_names): # Require a one-dimensional list of times, one per phase.
            raise ValueError("Need one time per phase, in sorted phase order")
        if not np.isfinite(time_res).all() or not np.all(np.diff(time_res) > 0):
            raise ValueError("Times must be finite and strictly increasing")
        if not np.isclose(time_res[0], 0): # other times in relation to precontrast time (i.e. 0)
            raise ValueError("Precontrast time must be zero")
        if not np.isfinite([early_time, late_time, auc_end, baseline_threshold, ser_threshold]).all():
            raise ValueError("Feature times and thresholds must be finite")
        if not 0 < early_time < late_time or auc_end <= 0:
            raise ValueError("Invalid feature times")
        if baseline_threshold < 0 or ser_threshold <= 0:
            raise ValueError("Invalid signal thresholds")

        # Combine the individual phase arrays into one table
        # Each row follows one tumour voxel across all phases
        # Each column contains all tumour voxels from one phase
        signals = np.column_stack([self.phase_signals[phase] for phase in phase_names]).astype(float, copy=False) # don't need a copy. in fact a copy would unnecessarily take up memory
        baseline = signals[:, 0] # selects precontrast signal. i.e. column 0, and all rows of that column. remember that at this point, each time phase information is 1D
        # Keep a voxel only if every phase has a finite signal
        # AND its baseline exceeds the specified threshold.
        valid = np.isfinite(signals).all(axis=1) & (baseline > baseline_threshold) # bool

        # Stop if every voxel was excluded.
        if not valid.any():
            raise ValueError("No valid tumour voxels")

        # Store this for quality checking, outside the prediction feature vector.
        self.valid_voxel_fraction = float(valid.mean()) # this basically stores the proportion of True values
        signals = signals[valid] # keeps just the valid signals. 2D vector
        baseline = signals[:, 0] # re-get the baseline. remember this makes everything a 1D vector. 

        # Convert baseline from shape (voxels,) to (voxels, 1).
        # NumPy then subtracts/divides each row by that voxel's own baseline.
        enhancement = (signals - baseline[:, None]) / baseline[:, None] # (signal - baseline)/baseline
        # ^ None indexing --> e.g. [100, 200], shape (2,) --> [[100], [200]], shape (2, 1) i.e. basically turns the 1D vector into 2D so it can be used alongside signals, which is 2D

        del signals

        def enhancement_at(target_time): # Helper used for early/late enhancement and the AUC endpoint. Assumes that enhancement changes at a constant rate between two time points
            # Do not estimate values before the first postcontrast observation
            # or after the final observation.
            # Return one missing value per retained voxel instead.
            if not time_res[1] <= target_time <= time_res[-1]:
                return np.full(len(baseline), np.nan) # jsut for future convenience. AI recommendation.

            right = np.searchsorted(time_res, target_time) # returns the index where one can insert target_time and still have time_res sorted
            if time_res[right] == target_time:
                return enhancement[:, right]
            left = right - 1

            # calculate how far the target lies between those acquisitions. e.g. weight = 0.5 means halfway between.
            weight = (target_time - time_res[left]) / (time_res[right] - time_res[left])
            return enhancement[:, left] + weight * (enhancement[:, right] - enhancement[:, left]) # this is an estimate

        voxel_features = defaultdict() # to store one array of voxel values for each kinetic parameter.
        voxel_features["peak_enhancement"] = enhancement[:, 1:].max(axis=1) # axis=1 means calculate across columns/phases, and the output is the peak enhancement for each voxel e.g. [0, 1, 2], [1, 5, 2] --> [2, 5]
        peak_index = enhancement[:, 1:].argmax(axis=1) + 1 # gives the index for the above. + 1 because the baseline phase is not included
        voxel_features["observed_peak_time_s"] = time_res[peak_index] # store the acquisition time of the peak

        slopes = np.diff(enhancement, axis=1) / np.diff(time_res)

        voxel_features["maximum_upslope_per_s"] = slopes.max(axis=1)
        del slopes

        # obtain enhancement at the predefined early and late times.
        early_enhancement = enhancement_at(early_time)
        late_enhancement = enhancement_at(late_time)

        #voxel_features["late_enhancement"] = late_enhancement # needed?

        ser = np.full(len(baseline), np.nan) # Signal Enhancement Ratio, starting all nans
        valid_ser = np.isfinite(early_enhancement) & np.isfinite(late_enhancement) & (np.abs(late_enhancement) > ser_threshold) # ser_threshold so the values don't explode

        # SER = early relative enhancement / late relative enhancement.
        ser[valid_ser] = early_enhancement[valid_ser] / late_enhancement[valid_ser]

        voxel_features["ser"] = ser

        auc = np.full(len(baseline), np.nan)
        # Calculate AUC only if its endpoint lies within postcontrast coverage.
        if time_res[1] <= auc_end <= time_res[-1]:
            # One running area total per voxel.
            auc = np.zeros(len(baseline))

            # Visit each interval between consecutive acquisitions.
            for i in range(len(time_res) - 1):
                if time_res[i] >= auc_end:
                    break

                interval_end = min(time_res[i + 1], auc_end)
                end_enhancement = enhancement_at(interval_end)
                auc += 0.5 * (enhancement[:, i] + end_enhancement) * (interval_end - time_res[i]) # Trapezoid approx.

        voxel_features["enhancement_auc_s"] = auc
        for feature_name, values in voxel_features.items(): # the following is necessary so that each patient is given the same number of feature values

            # Exclude missing/infinite values before calculating percentiles.
            values = values[np.isfinite(values)]
            # If the parameter is unavailable, retain four missing summaries.
            if len(values) == 0:
                summaries = [np.nan, np.nan, np.nan, np.nan]
            else:
                # Calculate distribution percentiles.
                p10, p25, median, p75, p90 = np.percentile(values, [10, 25, 50, 75, 90])

                # IQR = 75th percentile minus 25th percentile.
                summaries = [median, p75 - p25, p10, p90]

            # Pair each summary with its name and save it.
            for summary_name, value in zip(["median", "iqr", "p10", "p90"], summaries):
                self.features[f"{feature_name}_{summary_name}"] = float(value)

        # Return 24 numerical features and their corresponding names.
        return np.array(list(self.features.values()), dtype=np.float32), list(self.features.keys())

    def get_tofts_feature_vector(self, aif, t10_s: float, tr_s: float, flip_angle_deg: float, relaxivity: float):
        if self.time_res is None:
            raise ValueError("need time_res")

        time_res = self.time_res
        phase_names = sorted(self.phase_signals)
        if len(phase_names) < 4 or phase_names[0] != 0:
            raise ValueError("Expected phase 0 and at least three postcontrast phases for this pilot")
        if time_res.shape != (len(phase_names),):
            raise ValueError("Need one acquisition time per phase, in sorted phase order")
        if not np.isfinite(time_res).all() or time_res[0] != 0 or np.any(np.diff(time_res) <= 0):
            raise ValueError("Times must start at zero and increase in seconds")

        # Rows are voxels, columns are phases.
        signals = np.column_stack([self.phase_signals[phase] for phase in phase_names])
        valid = np.isfinite(signals).all(axis=1) & (signals[:, 0] > 0)

        if not valid.any():
            raise ValueError("No valid tumour voxels")

        mean_signal = signals[valid].mean(axis=0, dtype=np.float64)
        del signals

        # SEPAL expects percentage enhancement, e.g. 50 for a 50% increase.
        baseline = mean_signal[0]
        enhancement_pct = 100 * (mean_signal - baseline) / baseline

        converter = EnhToConcSPGR(tr_s, flip_angle_deg, relaxivity)
        concentration = converter.proc(enhancement_pct, t10_s)

        if not np.isfinite(concentration).all():
            raise ValueError("Signal conversion produced non-finite concentrations")

        # Calculate the model on a uniform grid, then evaluate it at the
        # actual acquisition times. Only measured points enter the fit.
        model_times = np.arange(0, np.ceil(time_res[-1]) + 1) #If the last acquisition was at 498 s, model_times is [0, 1, 2, ..., 498]
        model = Tofts(model_times, aif, fixed_delay=0)

        def predicted_concentration(parameters):
            model_curve, _, _ = model.conc(*parameters)
            return np.interp(time_res, model_times, model_curve)

        def residuals(parameters):
            return predicted_concentration(parameters) - concentration

        # Bounds follow SEPAL's upper bounds and require positive Ktrans and ve.
        fit = least_squares(residuals, x0=[0.01, 0.2], bounds=([1e-8, 1e-8], [1.0, 1.0]))

        if not fit.success:
            raise RuntimeError(f"Tofts fit failed: {fit.message}")

        ktrans, ve = fit.x
        kep = ktrans / ve

        # Keep these for plotting and quality checks. AI
        self.tofts_concentration = concentration
        self.tofts_fitted_curve = predicted_concentration(fit.x)
        self.tofts_rmse_mm = float(np.sqrt(np.mean(fit.fun ** 2)))
        self.tofts_at_bound = bool(np.any(fit.active_mask))

        names = ["tofts_ktrans_per_min", "tofts_ve", "tofts_kep_per_min"]
        return np.array([ktrans, ve, kep], dtype=np.float32), names

class DeepStaticRadiomics:
    def give_code(self) -> str:
        return "DR"

    def __init__(self, encoder=pysera): # default to pysera for now
        self.encoder = encoder
        self.features = None
        self.patient_id = None
        self.phase = None

    def extract(self, image, mask, resultpath: str="./pysera_output", ep: bool=False):
        run_image_geometry_checks(image, mask)
        if self.patient_id is None or self.phase is None:
            raise ValueError("need to apply patient_id and phase first")

        output_path = Path(resultpath)/f"patient_{self.patient_id}"/f"phase_{self.phase}"
        output_path.mkdir(parents=True, exist_ok=True)
        image_array = sitk.GetArrayFromImage(image).astype(np.float32)
        mask_array = sitk.GetArrayFromImage(mask).astype(np.uint8)
        results = self.encoder.process_batch(image_input=image_array, mask_input=mask_array, output_path=str(output_path), extraction_mode='deep_feature', deep_learning_model='resnet50', enable_parallelism=ep, roi_num=1, roi_selection_mode="per_img")
        # process_batch returns a dictionary. features in 'features_extracted'
        if not results['success']:
            raise RuntimeError(results['error'])
        features_extracted = results['features_extracted']
        features_nums = features_extracted.select_dtypes(include=np.number)
        features_extracted = results["features_extracted"]

        if len(features_extracted) != 1:
            raise ValueError(f"Expected one PySERA feature row, got {len(features_extracted)}")

        features_nums = features_extracted.select_dtypes(include=np.number)
        self.features = {fname: float(feature) for fname, feature in features_nums.iloc[0].to_dict().items()}

        return self.features

    def apply_id_and_phase(self, patient_id, phase):
        self.patient_id = patient_id
        self.phase = phase

    def get_feature_vector(self):
        return list(self.get_features().values()), list(self.get_features().keys())

    def get_features(self):
        if self.features is not None:
            return self.features
    
class DeepTempRadiomics:
    def give_code(self) -> str:
        return "DT"

    def __init__(self):
        pass

