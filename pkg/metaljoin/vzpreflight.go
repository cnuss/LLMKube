/*
Copyright 2026.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package metaljoin

// VZPreflightCommand is the metal-agent subcommand that runs the vz preflight
// of the host and the agent binary, and exits 1 naming each failed check.
// llmkube metal join runs it before it installs an agent with
// --enable-experimental-vz, and tells an agent binary that has it from one
// that does not by finding this word in the binary.
const VZPreflightCommand = "vz-preflight"
