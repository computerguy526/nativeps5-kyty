#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
# Keel census (design row G11): see census.py for the subcommands.
exec python3 -I "$(dirname "$0")/census.py" "$@"
