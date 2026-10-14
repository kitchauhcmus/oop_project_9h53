# Copyright 2018 The Cornac Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
import os
from datetime import datetime
from .result import ExperimentResult
from .result import CVExperimentResult
from ..metrics.ranking import RankingMetric
from cornac.models.recommender import Recommender

class Experiment:
    """Chạy nhiều model với cùng phương pháp đánh giá và danh sách metric."""

    def __init__(self, eval_method, models, metrics, show_validation=True, verbose=False, save_dir=None):
        self.eval_method = eval_method
        self.models = self._validate_models(models)
        self.metrics = self._validate_metrics(metrics)
        self.show_validation = show_validation
        self.verbose = verbose
        self.save_dir = save_dir
        self.result = None
        self.val_result = None

    @staticmethod
    def _validate_models(input_models):
        if not hasattr(input_models, '__len__'):
            raise ValueError('models have to be an array but {}'.format(type(input_models)))
        valid_models = []
        for model in input_models:
            if isinstance(model, Recommender):
                valid_models.append(model)
        return valid_models

    @staticmethod
    def _validate_metrics(input_metrics):
        if not hasattr(input_metrics, '__len__'):
            raise ValueError('metrics have to be an array but {}'.format(type(input_metrics)))
        valid_metrics = []
        for metric in input_metrics:
            if not isinstance(metric, RankingMetric):
                raise ValueError('Only recsys.metrics.RankingMetric instances are supported')
            valid_metrics.append(metric)
        return valid_metrics

    def _create_result(self):
        from ..eval_methods.cross_validation import CrossValidation
        if isinstance(self.eval_method, CrossValidation):
            self.result = CVExperimentResult()
        else:
            self.result = ExperimentResult()
            if self.show_validation and self.eval_method.val_set is not None:
                self.val_result = ExperimentResult()

    def run(self):
        """Chạy các model, in bảng điểm và lưu kết quả theo cấu hình."""
        self._create_result()
        if self.verbose:
            self.eval_method.verbose = self.verbose
            for model in self.models:
                model.verbose = self.verbose
        for model in self.models:
            test_result, val_result = self.eval_method.evaluate(model=model, metrics=self.metrics, show_validation=self.show_validation)
            self.result.append(test_result)
            if self.val_result is not None:
                self.val_result.append(val_result)
            if self.save_dir and (not isinstance(self.result, CVExperimentResult)):
                model.save(self.save_dir)
        output = ''
        if self.val_result is not None:
            output += '\nVALIDATION:\n...\n{}'.format(self.val_result)
        output += '\nTEST:\n...\n{}'.format(self.result)
        print(output)
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S-%f')
        save_dir = '.' if self.save_dir is None else self.save_dir
        output_file = os.path.join(save_dir, 'CornacExp-{}.log'.format(timestamp))
        with open(output_file, 'w') as f:
            f.write(output)
