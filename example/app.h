// SPDX-License-Identifier: MIT
// The authors below grant copyright rights under the MIT license:
// Copyright (c) 2025 Nick Klingensmith
// Copyright (c) 2025 Qualcomm Technologies, Inc.

#pragma once

#include <sk_renderer.h>
#include "tools/pacer.h"
#include <stdbool.h>
#include <stdint.h>

// Platform-agnostic application interface
// The app works entirely with sk_renderer abstractions and knows nothing about SDL, surfaces, or windowing

// Application state (opaque to platform layer)
typedef struct app_t app_t;

// Keyboard input
typedef enum {
	app_key_left,
	app_key_right,
} app_key_;

// Lifecycle functions
app_t* app_create (int32_t start_scene);  // start_scene: scene index to start with (-1 for default)
void   app_destroy(app_t* app);

// Scene management
void    app_set_scene  (app_t* app, int32_t scene_index);
int32_t app_scene_index(app_t* app);
int32_t app_scene_count(app_t* app);

// Rendering configuration
void    app_set_resolve_mode  (app_t* app, int32_t mode);     // enum resolve_mode_ index, see resolve_mode_names
int32_t app_resolve_mode_count(void);                         // resolve_mode_max, the exclusive upper bound
void    app_set_msaa          (app_t* app, int32_t samples);  // 1 = MSAA off; call before the first frame
void    app_set_viewport_scale(app_t* app, float scale);      // 0.25 to 1, the active viewport within the render target

// Input handling
void app_key_press     (app_t* app, app_key_ key);
void app_set_frame_time(app_t* app, float frame_time_ms);
void app_set_refresh_rate(app_t* app, float refresh_hz);  // 0 when the platform can't report it

// Frame pacing. The app owns the choices and the overlay; the platform loop
// owns the window and surface and applies them through the pacer.
void              app_set_run_ahead    (app_t* app, pacer_run_ahead_ run_ahead);
pacer_run_ahead_  app_run_ahead        (app_t* app);
void              app_set_fullscreen   (app_t* app, bool fullscreen);
bool              app_fullscreen       (app_t* app);
void              app_set_present_mode (app_t* app, skr_present_mode_ active);  // what the surface is doing, for the panel
void              app_add_timing       (app_t* app, const skr_frame_timing_t* opt_frame, const skr_present_info_t* presents, int32_t count);  // this frame's timing and the drained present history, for the overlay

// Per-frame functions
void app_update        (app_t* app, float delta_time);
void app_idle          (app_t* app);  // Between frames, outside skr_renderer_frame_begin/end
void app_render        (app_t* app, skr_tex_t* render_target, int32_t width, int32_t height);

// ImGui UI building (builds the UI, does NOT render)
void app_render_imgui(app_t* app, skr_tex_t* render_target, int32_t width, int32_t height);
