# AlgoTom FBP Optimizer

Standalone GUI to tune AlgoTom FBP reconstruction parameters on a
pre-processed CT checkpoint (the HDF5 written by `rust_ct_reconstruction`:
attenuation data with `/angles_rad` and `/center_of_rotation`). Uses
algotom's `fbp_reconstruction`, like the pipeline's white-beam CLI.

## Workflow

1. Open a checkpoint (command-line argument or the 📂 button).
2. Pick two slices on the projection view (red and cyan lines).
3. Adjust the parameters — the smoothing **filter** (none, hann, bartlett,
   blackman, hamming, nuttall, parzen, triang) in the open section; the
   GPU toggle, circle mask ratio, FFT padding and the center of rotation
   behind the password-locked **Advanced** section.
4. **▶ Evaluate** reconstructs the two selected slices through the real
   `algotom` (from the `all_ct_reconstruction_development` pixi
   environment) and shows them side by side — FBP reconstructs each
   sinogram row independently, so this takes seconds. Every run lands in
   the **Run history** with slice thumbnails (hover to enlarge); its `use`
   buttons restore the parameters of a previous run.
5. **💾 Save** writes `algotom_fbp_config` (JSON) into the checkpoint's
   `/metadata`; `rust_ct_reconstruction` restores it automatically and
   later AlgoTom FBP reconstructions use these parameters.

Defaults follow the pipeline: `hann` filter, `edge` pad mode with
automatic padding, mask ratio 1.0, CPU, center seeded from the checkpoint.

## Running

```bash
./launch_algotom_fbp_optimizer.sh [checkpoint.h5]
```

Requires a graphical session; the launch script rebuilds when sources
changed. `--called-from-app` additionally prints the saved JSON on stdout
for a driving application.
