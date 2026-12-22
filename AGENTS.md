# Golden Retina agent instructions

## Training data location

Unless the user explicitly specifies otherwise, training files and datasets must never touch the Mac. Keep training inputs, downloaded datasets, extracted images, labels, manifests containing training data, caches, and training intermediates on the authorized Lenovo or another explicitly approved remote host.

Run downloads, extraction, preprocessing, and training remotely. Do not route data through the Mac, including temporary directories, sync folders, local containers, or SSH streams. Use remote commands over SSH and verify destination paths before transferring or creating files.

Code and documentation may be edited on the Mac. Only move approved non-training artifacts or aggregate reports to the Mac after checking their contents and applicable dataset terms. Never publish raw datasets, private manifests, or credentials.

Record explicit user exceptions and their scope before changing this rule. See PROJECT_MEMORY.md for the standing project preference.
