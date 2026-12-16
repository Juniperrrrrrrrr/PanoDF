"""SAM2-based robust supervision on the unchanged SPaGS reconstruction core."""
import torch
from copy import copy
import Framework
from Methods.SPaGS.Trainer import SPaGSTrainer
from Methods.Base.utils import preTrainingCallback, trainingCallback

@Framework.Configurable.configure(
    PANO_ENABLED=False,
    PANO_SAM2_CHECKPOINT='',
    PANO_SAM2_CONFIG='configs/sam2.1/sam2.1_hiera_s.yaml',
    PANO_FUSION_CHECKPOINT='',
    PANO_ROTATIONS=3,
    PANO_POSITION_ENCODING=True,
    DENSIFY_START_ITERATION=10_000,
    DENSIFY_END_ITERATION=20_000,
    PANO_MASK_BEGIN=500,
)
class PanoDFTrainer(SPaGSTrainer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.robust = None
        if self.PANO_ENABLED:
            from Methods.PanoDF.Robust import RobustSupervisor
            self.robust = RobustSupervisor(
                repo='', base_checkpoint=self.PANO_SAM2_CHECKPOINT,
                adapted_checkpoint='', model_config=self.PANO_SAM2_CONFIG,
                output_directory=self.model.output_directory,
                backend='sam2-multirotation',
                multirotation=dict(rotations=self.PANO_ROTATIONS, mode='cnn',
                    checkpoint=self.PANO_FUSION_CHECKPOINT, position_encoding=self.PANO_POSITION_ENCODING))

    @preTrainingCallback(priority=30)
    def prepareFeatures(self, _, dataset):
        if self.robust is not None:
            self.robust.prepare(self.model.gaussians.get_positions.device)

    @trainingCallback(priority=100)
    def trainingIteration(self, iteration, dataset):
        if not self.PANO_ENABLED:
            return super().trainingIteration(iteration, dataset)
        self.model.train()
        dataset.train()
        self.loss.train()
        self.model.gaussians.update_learning_rate(iteration + 1)
        sample = self.train_sampler.get(dataset=dataset)
        properties = sample['camera_properties']
        coarse_prediction = None
        if self.PANO_MASK_BEGIN <= iteration < 20000:
            coarse_properties = copy(properties)
            coarse_properties.width = properties.width // 4
            coarse_properties.height = properties.height // 4
            coarse_properties._precomputed_rays = None
            for attr in ('focal_x', 'focal_y', 'principal_offset_x', 'principal_offset_y'):
                value = getattr(properties, attr, None)
                if value is not None:
                    setattr(coarse_properties, attr, value / 4)
            coarse_camera = copy(dataset.camera)
            coarse_camera.setProperties(coarse_properties)
            # Detached residual-only pass runs BEFORE the normal pass, keeping
            # normal-render backward buffers and densification metadata intact.
            with torch.no_grad():
                coarse_prediction = self.renderer.renderImageTraining(
                    camera=coarse_camera, update_densification_info=False,
                    use_distance_scaling=False).detach().clone()
            assert coarse_prediction.shape[-2:] == (properties.height // 4, properties.width // 4)
        dataset.camera.setProperties(properties)
        image = self.renderer.renderImageTraining(
            camera=dataset.camera,
            update_densification_info=iteration <= self.DENSIFY_END_ITERATION,
            use_distance_scaling=self.USE_DISTANCE_SCALING)
        loss = self.robust.reconstruction(
            image, properties.rgb, sample['sample_id'], iteration, self.loss,
            mask_begin=self.PANO_MASK_BEGIN, coarse_prediction=coarse_prediction)
        loss.backward()

    @trainingCallback(active='USE_OPACITY_RESET', priority=80,
        start_iteration='OPACITY_RESET_INTERVAL', end_iteration='DENSIFY_END_ITERATION',
        iteration_stride='OPACITY_RESET_INTERVAL')
    @torch.no_grad()
    def resetOpacities(self, iteration, dataset):
        # Preserve the baseline reset exactly; only notify the mask learner.
        super().resetOpacities(iteration, dataset)
        if (iteration != self.DENSIFY_END_ITERATION and self.robust is not None
                and self.robust.learner is not None):
            self.robust.learner.last_reset = iteration
