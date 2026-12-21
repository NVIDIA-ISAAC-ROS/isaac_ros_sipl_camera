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

import importlib.util
from pathlib import Path

from isaac_ros_sipl_camera.launch_utils import (
    encoder_input,
    force_rgb8_for_image_proc,
    validate_resize_dimensions,
)
from launch import LaunchContext
from launch.utilities import perform_substitutions
from launch_ros.utilities import evaluate_parameters, to_parameters_list
import pytest
import yaml


_LAUNCH_FILE = Path(__file__).parents[1] / 'launch' / 'sipl_multi_camera.launch.py'
_SPEC = importlib.util.spec_from_file_location('sipl_multi_camera_launch', _LAUNCH_FILE)
_LAUNCH = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_LAUNCH)


def test_h264_rejects_top_level_nv24(tmp_path):
    """Reject a YAML-native NV24 stream even without per-camera overrides."""
    params = tmp_path / 'cameras.yaml'
    params.write_text(
        'sipl_multi_camera:\n'
        '  ros__parameters:\n'
        '    encoding_desired: nv24\n'
        '    cameras: [left, right]\n',
        encoding='utf-8')

    with pytest.raises(RuntimeError, match='left, right'):
        _LAUNCH._validate_nv12_inputs(str(params), ['left', 'right'], '')


def test_native_launch_override_takes_precedence(tmp_path):
    """Allow an explicit NV12 native override of the YAML base encoding."""
    params = tmp_path / 'cameras.yaml'
    params.write_text(
        'sipl_multi_camera:\n'
        '  ros__parameters:\n'
        '    encoding_desired: nv24\n'
        '    cameras: [left]\n',
        encoding='utf-8')

    _LAUNCH._validate_nv12_inputs(str(params), ['left'], 'nv12')


def test_empty_camera_encoding_inherits_top_level_nv24(tmp_path):
    """Treat an empty per-camera encoding as inheritance from the base encoding."""
    params = tmp_path / 'cameras.yaml'
    params.write_text(
        'sipl_multi_camera:\n'
        '  ros__parameters:\n'
        '    encoding_desired: nv24\n'
        '    cameras: [left]\n'
        '    camera:\n'
        '      left:\n'
        '        encoding: ""\n',
        encoding='utf-8')

    with pytest.raises(RuntimeError, match='left'):
        _LAUNCH._validate_nv12_inputs(str(params), ['left'], '')


@pytest.fixture(params=['sipl_camera', 'sipl_stereo_camera', 'sipl_multi_camera'])
def camera_launch(request):
    path = _LAUNCH_FILE.with_name(f'{request.param}.launch.py')
    spec = importlib.util.spec_from_file_location(request.param, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return request.param, module


def _launch_context(param_file, namespace='', **overrides):
    context = LaunchContext()
    context.launch_configurations.update({
        'param_file': str(param_file),
        'encoding_desired': '',
        'target_container': 'test_container',
        'enable_rectify': 'false',
        'enable_encoding': 'false',
        'enable_resize': 'false',
        'resize_width': '640',
        'resize_height': '480',
        'enforce_stereo_pairs': 'false',
        'log_level': '',
        'camera_namespace': namespace,
    })
    context.launch_configurations.update(overrides)
    return context


def _launch_nodes(module, context, monkeypatch):
    monkeypatch.setattr(
        module, 'LoadComposableNodes',
        lambda **kwargs: kwargs['composable_node_descriptions'])
    return module.launch_setup(context)[-1]


def _node_parameters(context, node):
    name = perform_substitutions(context, node.node_name)
    namespace = perform_substitutions(context, node.node_namespace or [])
    parameters = to_parameters_list(
        context, name, namespace, evaluate_parameters(context, node.parameters))
    return {parameter.name: parameter.value for parameter in parameters}


def _camera_parameters(module, param_file, namespace, monkeypatch):
    context = _launch_context(param_file, namespace)
    return _node_parameters(context, _launch_nodes(module, context, monkeypatch)[-1])


def _node_remappings(context, node):
    return {
        perform_substitutions(context, source): perform_substitutions(context, destination)
        for source, destination in node.remappings or []
    }


@pytest.mark.parametrize('enforce', [False, True])
def test_stereo_camera_pair_gating(enforce, tmp_path, monkeypatch):
    """Preserve stereo launch gate names, parameters and topic remappings."""
    path = _LAUNCH_FILE.with_name('sipl_stereo_camera.launch.py')
    spec = importlib.util.spec_from_file_location('sipl_stereo_camera_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    params = tmp_path / 'stereo.yaml'
    params.write_text(yaml.safe_dump({'sipl_stereo_camera': {'ros__parameters': {
        'align_stereo_timestamps': not enforce,
    }}}), encoding='utf-8')
    context = _launch_context(params, '/robot', enforce_stereo_pairs=str(enforce).lower())
    nodes = _launch_nodes(module, context, monkeypatch)
    camera = nodes[-1]
    assert _node_parameters(context, camera)['align_stereo_timestamps'] is True
    assert _node_remappings(context, camera) == ({
        f'{side}/{topic}': f'{side}/{topic}_unsynced'
        for side in ('left', 'right') for topic in ('image_raw', 'camera_info')
    } if enforce else {})
    gates = nodes[:-1]
    assert len(gates) == (1 if enforce else 0)
    if enforce:
        gate = gates[0]
        assert perform_substitutions(context, gate.node_name) == 'stereo_pair_sync'
        assert perform_substitutions(context, gate.node_namespace) == '/robot'
        assert _node_parameters(context, gate) == {
            'mode': 'stereo', 'X': 0, 'Y': 1, 'sync_queue_size': 5}
        assert _node_remappings(context, gate) == {
            'image_1': 'left/image_raw_unsynced',
            'image_1_drop': 'left/image_raw',
            'camera_info_1': 'left/camera_info_unsynced',
            'camera_info_1_drop': 'left/camera_info',
            'image_2': 'right/image_raw_unsynced',
            'image_2_drop': 'right/image_raw',
            'camera_info_2': 'right/camera_info_unsynced',
            'camera_info_2_drop': 'right/camera_info'}


@pytest.mark.parametrize('enforce', [False, True])
def test_multi_camera_stereo_pair_gating(enforce, tmp_path, monkeypatch):
    """Gate two stereo pairs independently without remapping the unpaired camera."""
    namespaces = {
        'front_left': '/front/left', 'front_right': 'front/right',
        'rear_left': 'rear/left', 'rear_right': 'rear/right', 'mono': 'wrist',
    }
    params = tmp_path / 'cameras.yaml'
    params.write_text(yaml.safe_dump({'sipl_multi_camera': {'ros__parameters': {
        'cameras': list(namespaces),
        'camera': {name: {'topic_namespace': ns, 'yuv_color_spec': 'bt709'}
                   for name, ns in namespaces.items()},
        'stereo_pairs': ['front_left, front_right', 'rear_left,rear_right'],
        'align_stereo_timestamps': False,
    }}}), encoding='utf-8')
    monkeypatch.setattr(_LAUNCH, '_clock_warning', lambda: None)
    monkeypatch.setattr(_LAUNCH, 'load_camera_sizes', lambda _: {
        name: (1920, 1200) for name in namespaces})
    context = _launch_context(
        params, '/robot', enforce_stereo_pairs=str(enforce).lower(), encoding_desired='rgb8')
    nodes = _launch_nodes(_LAUNCH, context, monkeypatch)
    camera = nodes[-1]
    assert _node_parameters(context, camera)['align_stereo_timestamps'] is enforce
    gates = [node for node in nodes if perform_substitutions(
        context, node.node_plugin).endswith('CameraDropNode')]
    assert len(gates) == (2 if enforce else 0)
    camera_remappings = _node_remappings(context, camera)
    if enforce:
        assert camera_remappings == {
            f'{ns.lstrip("/")}/{topic}': f'{ns.lstrip("/")}/{topic}_unsynced'
            for name, ns in namespaces.items() if name != 'mono'
            for topic in ('image_raw', 'camera_info')}
        for gate, expected in zip(gates, [
            ('front/left/image_raw_unsynced', 'front/right/image_raw_unsynced'),
            ('rear/left/image_raw_unsynced', 'rear/right/image_raw_unsynced'),
        ]):
            remappings = _node_remappings(context, gate)
            assert (remappings['image_1'], remappings['image_2']) == expected
            assert perform_substitutions(context, gate.node_namespace) == '/robot'
        assert len({perform_substitutions(context, gate.node_name) for gate in gates}) == 2
    else:
        assert camera_remappings == {}
    converters = [node for node in nodes if perform_substitutions(
        context, node.node_plugin).endswith('ImageFormatConverterNode')]
    assert len(converters) == len(namespaces)
    assert {_node_remappings(context, node)['image_raw'] for node in converters} == {
        f'{ns.lstrip("/")}/image_raw' for ns in namespaces.values()}


def test_disabled_gating_preserves_timestamp_alignment(tmp_path, monkeypatch):
    params = tmp_path / 'cameras.yaml'
    params.write_text(yaml.safe_dump({'sipl_multi_camera': {'ros__parameters': {
        'cameras': ['left', 'right'],
        'stereo_pairs': ['left,right'],
        'align_stereo_timestamps': True,
    }}}), encoding='utf-8')
    monkeypatch.setattr(_LAUNCH, '_clock_warning', lambda: None)
    context = _launch_context(params)
    nodes = _launch_nodes(_LAUNCH, context, monkeypatch)
    assert len(nodes) == 1
    assert _node_parameters(context, nodes[0])['align_stereo_timestamps'] is True


@pytest.mark.parametrize('pairs', [
    [], 'left,right', ['left'], ['left,right,mono'], ['left,unknown'],
    ['left,left'], ['left,right', 'right,mono'],
])
def test_gating_rejects_invalid_stereo_pairs(pairs):
    with pytest.raises(RuntimeError, match='stereo_pairs'):
        _LAUNCH._stereo_pairs({'stereo_pairs': pairs}, ['left', 'right', 'mono'])


def test_resize_preserves_native_override(camera_launch, tmp_path, monkeypatch):
    """Keep the NV12 override on the camera and RGB8 on the converter."""
    name, module = camera_launch
    calibration = tmp_path / 'camera_info.yaml'
    calibration.write_text('image_width: 1920\nimage_height: 1536\n', encoding='utf-8')
    params = tmp_path / 'camera.yaml'
    params.write_text(
        f'{name}:\n'
        '  ros__parameters:\n'
        '    encoding_desired: nv24\n'
        f'    camera_info_url: {calibration}\n'
        '    cameras: [left]\n'
        '    camera:\n'
        '      left:\n'
        '        yuv_color_spec: bt709\n'
        f'        camera_info_url: {calibration}\n', encoding='utf-8')
    context = _launch_context(
        params, encoding_desired='nv12', enable_resize='true', enable_encoding='true')
    nodes = _launch_nodes(module, context, monkeypatch)
    assert _node_parameters(context, nodes[-1])['encoding_desired'] == 'nv12'
    converters = [
        node for node in nodes
        if perform_substitutions(context, node.node_plugin).endswith('ImageFormatConverterNode')
    ]
    assert len(converters) == (2 if name == 'sipl_stereo_camera' else 1)
    assert all(_node_parameters(context, node)['encoding_desired'] == 'rgb8'
               for node in converters)

    # Without the override, reject NV24 even when H.264 is disabled.
    context = _launch_context(params, enable_resize='true')
    with pytest.raises(RuntimeError, match='nv24'):
        _launch_nodes(module, context, monkeypatch)


def test_resize_rejects_per_camera_nv24(tmp_path, monkeypatch):
    params = tmp_path / 'cameras.yaml'
    params.write_text(
        'sipl_multi_camera:\n'
        '  ros__parameters:\n'
        '    cameras: [left]\n'
        '    camera.left.encoding: nv24\n', encoding='utf-8')
    context = _launch_context(params, encoding_desired='nv12', enable_resize='true')
    with pytest.raises(RuntimeError, match='native nv24.*left'):
        _launch_nodes(_LAUNCH, context, monkeypatch)


def test_namespaced_launch_keeps_camera_parameters(camera_launch, tmp_path, monkeypatch):
    name, module = camera_launch
    calibration = tmp_path / 'camera_info.yaml'
    calibration.write_text('image_width: 1920\nimage_height: 1536\n', encoding='utf-8')
    params = tmp_path / 'camera.yaml'
    params.write_text(
        f'{name}:\n'
        '  ros__parameters:\n'
        '    platform_config: S56C_1_SHF3L_2\n'
        '    link_mask: [0, 13]\n'
        f'    camera_info_url: {calibration}\n'
        '    cameras: [left]\n'
        '    camera:\n'
        '      left:\n'
        '        sensor_id: 2\n'
        f'        camera_info_url: {calibration}\n', encoding='utf-8')

    actual = _camera_parameters(module, params, '/robot', monkeypatch)

    assert actual['platform_config'] == 'S56C_1_SHF3L_2'
    assert list(actual['link_mask']) == [0, 13]
    assert actual['camera.left.sensor_id'] == 2


def test_native_launch_accepts_uncalibrated_camera(camera_launch, tmp_path, monkeypatch):
    name, module = camera_launch
    params = tmp_path / 'camera.yaml'
    params.write_text(
        f'{name}:\n'
        '  ros__parameters:\n'
        '    platform_config: S56C_1_SHF3L_2\n'
        '    cameras: [left]\n'
        '    camera:\n'
        '      left:\n'
        '        sensor_id: 2\n', encoding='utf-8')

    actual = _camera_parameters(module, params, '', monkeypatch)

    assert actual['platform_config'] == 'S56C_1_SHF3L_2'


@pytest.mark.parametrize('width,height', [(0, 480), (640, 0), (-1, 480)])
def test_resize_rejects_nonpositive_dimensions(width, height):
    """Reject invalid dimensions before loading any GPU components."""
    with pytest.raises(RuntimeError, match=f'{width}x{height}'):
        validate_resize_dimensions(width, height)


def test_encoder_uses_resized_image_when_resize_is_enabled():
    """Encode the configured derivative instead of the native camera image."""
    topic = encoder_input(
        '/head/left/image_raw', '/head/left/image_resize',
        True)

    assert topic == '/head/left/image_resize'


def test_encoder_preserves_native_input_when_resize_is_disabled():
    """Keep the existing native encoding behavior by default."""
    topic = encoder_input(
        '/head/left/image_raw', '/head/left/image_resize',
        False)

    assert topic == '/head/left/image_raw'


def test_force_rgb8_for_resize_and_rectify():
    """Native NV12/NV24 must convert to rgb8 before RectifyNode or ResizeNode."""
    encoding, logs = force_rgb8_for_image_proc(
        '', rectify_enabled=False, resize_enabled=True)
    assert encoding == 'rgb8'
    assert any('Resize' in message for message in logs)

    encoding, logs = force_rgb8_for_image_proc(
        'nv12', rectify_enabled=True, resize_enabled=False)
    assert encoding == 'rgb8'
    assert any('Rectify' in message for message in logs)

    encoding, logs = force_rgb8_for_image_proc(
        'bgr8', rectify_enabled=True, resize_enabled=True)
    assert encoding == 'bgr8'
    assert logs == []


@pytest.mark.parametrize('topic_namespace', ['head/left', '/head/left'])
def test_multi_camera_launch_wires_resized_outputs(tmp_path, topic_namespace, monkeypatch):
    """Load each resize node in the camera namespace with calibrated outputs."""
    camera_info = tmp_path / 'camera_info.yaml'
    camera_info.write_text(
        'image_width: 2560\n'
        'image_height: 1984\n',
        encoding='utf-8')
    params = tmp_path / 'cameras.yaml'
    params.write_text(
        'sipl_multi_camera:\n'
        '  ros__parameters:\n'
        '    cameras: [left]\n'
        '    camera:\n'
        '      left:\n'
        f'        topic_namespace: {topic_namespace}\n'
        '        yuv_color_spec: bt709\n'
        f'        camera_info_url: file://{camera_info}\n',
        encoding='utf-8')

    context = _launch_context(
        params, 'camera', enable_resize='true', target_container='camera_container')
    nodes = _launch_nodes(_LAUNCH, context, monkeypatch)
    converter_nodes = [
        node for node in nodes
        if perform_substitutions(context, node.node_plugin) ==
        'nvidia::isaac_ros::image_proc::ImageFormatConverterNode'
    ]
    assert len(converter_nodes) == 1
    resize_nodes = [
        node for node in nodes
        if perform_substitutions(context, node.node_plugin) ==
        'nvidia::isaac_ros::image_proc::ResizeNode'
    ]
    assert len(resize_nodes) == 1

    resize_node = resize_nodes[0]
    assert perform_substitutions(context, resize_node.node_name) == 'left_resize'
    assert perform_substitutions(context, resize_node.node_namespace) == 'camera'
    remappings = {
        perform_substitutions(context, source):
        perform_substitutions(context, destination)
        for source, destination in resize_node.remappings
    }
    assert remappings == {
        'image': 'head/left/image_converted',
        'camera_info': 'head/left/camera_info',
        'resize/image': 'head/left/image_resize',
        'resize/camera_info': 'head/left/camera_info_resize',
    }


@pytest.mark.parametrize(
    ('launch_name', 'image_topic', 'camera_info_topic'),
    [
        ('sipl_camera.launch.py', 'image_resize', 'camera_info_resize'),
        ('sipl_stereo_camera.launch.py',
         '{side}/image_resize', '{side}/camera_info_resize'),
        ('sipl_multi_camera.launch.py',
         '{ns}/image_resize', '{ns}/camera_info_resize'),
    ],
)
def test_all_camera_launches_expose_resize_outputs(
        launch_name, image_topic, camera_info_topic):
    """Keep optional resized image and CameraInfo outputs consistent."""
    source = (_LAUNCH_FILE.parent / launch_name).read_text()

    assert "'enable_resize'" in source
    assert "'resize_width'" in source
    assert "'resize_height'" in source
    assert 'ResizeNode' in source
    assert image_topic in source
    assert camera_info_topic in source
    assert 'image_converted' in source
    assert 'force_rgb8_for_image_proc' in source
