import unittest
import tempfile
import json
from pathlib import Path
from video_physical.lora_composition_study.a14b_v1_safety import flow_inputs, high_noise_sigma, set_and_check_adapter_state, checkpoint_manifest, verify_checkpoint_manifest, verify_a14b_selections, sha256, legacy_ziplora_render_weights


class Layer:
    def __init__(self):
        self.lora_A = {'force': 1, 'ties': 1}
        self.active_adapters = []
        self.disable_adapters = False

class Transformer:
    def __init__(self): self.layer = Layer()
    def modules(self): return [self.layer]

class Pipeline:
    def __init__(self): self.transformer = Transformer()
    def disable_lora(self): self.transformer.layer.disable_adapters = True
    def enable_lora(self): self.transformer.layer.disable_adapters = False
    def set_adapters(self, names, adapter_weights): self.transformer.layer.active_adapters = names

class SafetyTests(unittest.TestCase):
    def test_base_to_adapter_and_restart_state(self):
        pipe = Pipeline()
        self.assertFalse(set_and_check_adapter_state(pipe, None)['enabled'])
        state = set_and_check_adapter_state(pipe, {'force': 1.0})
        self.assertTrue(state['enabled'])
        self.assertFalse(pipe.transformer.layer.disable_adapters)
        self.assertEqual(pipe.transformer.layer.active_adapters, ['force'])
        self.assertFalse(set_and_check_adapter_state(pipe, None)['enabled'])
        self.assertTrue(set_and_check_adapter_state(pipe, {'ties': 1.0})['enabled'])

    def test_missing_and_invalid_adapters_rejected(self):
        with self.assertRaises(RuntimeError): set_and_check_adapter_state(Pipeline(), {'missing': 1})
        with self.assertRaises(ValueError): set_and_check_adapter_state(Pipeline(), {'force': float('nan')})
        with self.assertRaises(ValueError): set_and_check_adapter_state(Pipeline(), {'force': 0})
        with self.assertRaises(ValueError): set_and_check_adapter_state(Pipeline(), {})

    def test_checkpoint_manifest_detects_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); (base/'model_index.json').write_text('{}')
            (base/'weights.safetensors').write_bytes(b'weights')
            manifest=checkpoint_manifest(base)
            self.assertTrue(verify_checkpoint_manifest(base,manifest))
            (base/'weights.safetensors').write_bytes(b'changed-size')
            with self.assertRaises(ValueError): verify_checkpoint_manifest(base,manifest)

    def test_checkpoint_manifest_rejects_inventory_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); (base/'model_index.json').write_text('{}')
            (base/'weights.safetensors').write_bytes(b'weights')
            manifest=checkpoint_manifest(base)
            (base/'extra.safetensors').write_bytes(b'weights')
            with self.assertRaises(ValueError): verify_checkpoint_manifest(base,manifest)

    def test_selection_rejects_changed_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); adapters=root/'adapters'; methods=root/'methods'
            experts={}
            for expert in ('force','friction','restitution'):
                folder=adapters/expert; folder.mkdir(parents=True)
                (folder/'pytorch_lora_weights.safetensors').write_bytes(expert.encode())
                experts[expert]={'sha256':sha256(folder/'pytorch_lora_weights.safetensors')}
            for name in ('lorahub','ties','dare_ties','router'):
                folder=methods/name; folder.mkdir(parents=True)
                data={'selection_objective':'high_noise_flow_v1_seeded','base_manifest_sha256':'base','provenance':{'adapters':experts}}
                if name in ('ties','dare_ties'):
                    dest=folder/'fused_adapter'; dest.mkdir()
                    (dest/'pytorch_lora_weights.safetensors').write_bytes(name.encode())
                    data['output_adapter_sha256']=sha256(dest/'pytorch_lora_weights.safetensors')
                if name=='lorahub':
                    (folder/'selected_weights.json').write_text('{}'); data['selected_weights_sha256']=sha256(folder/'selected_weights.json')
                if name=='router': data['selected']={'temperature':0.5}
                (folder/'method_summary.json').write_text(json.dumps(data))
            self.assertTrue(verify_a14b_selections(methods,adapters,'base'))
            (methods/'ties'/'fused_adapter'/'pytorch_lora_weights.safetensors').write_bytes(b'tampered')
            with self.assertRaises(ValueError): verify_a14b_selections(methods,adapters,'base')

    def test_legacy_ziplora_render_weights(self):
        result = legacy_ziplora_render_weights({'ziplora_force_friction': .8, 'restitution': .6})
        self.assertEqual(result['ziplora_force_friction'], {'ziplora': 1.0})
        self.assertEqual(result['ziplora_plus_restitution'], {'ziplora': .8, 'restitution': .6})
        for invalid in ({}, {'ziplora_force_friction': 0, 'restitution': .6}, {'ziplora_force_friction': 1, 'restitution': float('nan')}):
            with self.assertRaises(ValueError): legacy_ziplora_render_weights(invalid)

    def test_high_noise_interpolation_and_stage(self):
        sigmas = [high_noise_sigma(i, 32, .875) for i in range(32)]
        self.assertTrue(all(.875 < x < 1 for x in sigmas))
        self.assertEqual(sigmas, sorted(sigmas))
        noisy, target, time = flow_inputs(4., 8., .9, 1000)
        self.assertAlmostEqual(noisy, 7.6)
        self.assertEqual(target, 4.)
        self.assertEqual(time, 900.)
        with self.assertRaises(ValueError): flow_inputs(4., 8., 1.1, 1000)

if __name__ == '__main__': unittest.main()
