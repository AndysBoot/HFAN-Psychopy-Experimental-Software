# HFAN-Psychopy-Experimental-Software
PsychoPy-based experimental software and data analysis scripts for HFAN, allowing for the tracking of eye movements and logging data during radiologist CT nodule detection trials.

# Plugins Needed
  - Pydicom
  - Numpy
  - PsychoPy EyeLink 


# PERSONAL NOTES
This READ.ME is still a work in progress, but it will become more fully fleshed out as the program comes to life. Feel free to change anything about the description or how the repository will be properly displayed(so everything before "PERSONAL NOTES")

In order to run the file, you must download it and run it specifically within "Coder View".

I switched from Builder View to Coder View as it proved to be too difficult to properly execute my code as the code grew more complex.

If there are any questions, just send me a message on Discord(server name is andy)


Now I will begin to keep a checklist of things that need to be fully implemented:

  1) Displaying the DICOM images(COMPLETED)
  2) Allowing the user to scroll through the images with the scroll wheel(COMPLETED)
  3) Allowing the user to change the window and level of each DICOM image(COMPLETED)
  4) Allow the user to change the anatomical plane of the DICOM file(COMPLETED)
  5) Allow the user to zoom in/out of the image(COMPLETED)
  6) Allow the user to guess where they think the nodule is located(COMPLETED)
  7) Sync all of the data from all previous steps with the eye tracker(IN PROGRESS)
  8) Feed this back to HFAN in a presentable way so they can do their research work

Here are some suggested controls to keep in mind(subject to change):
  1) scroll wheel should be for scrolling(accessing each individual slice of the dicom file)
  2) Holding right-click and dragging your mouse in a direction should change the level/window of the DICOM image
  3) Having some pre-built modes for window and level, that easily allow the user to see the different anatomical parts more clearly
  4) An idea for zooming in/out was holding left click and dragging your mouse, but we could try to look for a better solution
  5) Having some sort of visual indication to show the user which slice they are currently on
  6) Allowing the user to left-click and submit their answer.

If there is anything else important I've missed, please feel free to add on.

# Currently working on implementing
  Replay Script


# Steps for using replay scripts.
  1) Run experiment and record data
  2) You can either make a copy with the corrected times, or modify your original csv in place, and create a copy of your old csv.
        - IN PLACE:
            - py "{filepath for sync_telemetry_edf.py}" "{filepath of your original csv file}" --edf "{filepath of your edf file}" --in-place
            - Running this creates a new csv file called {session number}_telemetry_raw.cs
        - OUT OF PLACE
           - py "{filepath for sync_telemetry_edf.py}" "{filepath of your original csv file}" --edf "{filepath of your edf file}"
  3) (Optional) Verify the sync was successful
     - py "{filepath for verify_sync.py}" "{filepath of csv file}" --edf "{filepath of edf file}"
    
  4) Launching replay script
     - py "{filepath for replay_experiment.py}" "{filepath for csv file}" --edf "{filepath for edf file}"
       - add to save the video as a .mp4:
         --export-dir "C:\Users\asosa02\Downloads\replays\exported_videos"
          (add --no-truth to hide replay-only yellow ground-truth boxes, or --trial 1 to load a single trial).


# Controls
  Controls:
    SPACE       Play / Pause
    - , / .       Step -1 / +1 frame (or A / D)
    - [ / ]       Decrease / Increase playback speed (0.25x - 2x)
    - B           Cycle eye mode (BOTH / RIGHT / LEFT / AVG)
    - T           Toggle forced Ground-Truth nodule overlay
    - E / G       Toggle 1000 Hz EDF trail / CSV gaze crosshair
    - H           Toggle bottom debug HUD
    - N / P       Next / Previous trial
    - Q / ESC     Quit
