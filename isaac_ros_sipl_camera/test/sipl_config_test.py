# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Rules every bundled stereo calibration file pair must follow."""

from pathlib import Path

import pytest
import yaml


_CONFIG_DIR = Path(__file__).parents[1] / 'config'
_STEREO_CALIBRATIONS = sorted(_CONFIG_DIR.glob('mock_*left_camera_info.yaml'))


@pytest.mark.parametrize('left', _STEREO_CALIBRATIONS, ids=lambda path: path.name)
def test_stereo_calibration_pairs_match_their_eye(left):
    """Each file names itself; left is the reference camera (P Tx = 0), right has the baseline."""
    right = left.with_name(left.name.replace('left', 'right'))
    for path in (left, right):
        assert yaml.safe_load(path.read_text())['camera_name'] == path.stem
    assert yaml.safe_load(left.read_text())['projection_matrix']['data'][3] == 0.0
    assert yaml.safe_load(right.read_text())['projection_matrix']['data'][3] < 0.0
