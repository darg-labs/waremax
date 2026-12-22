# Security Policy

## Supported versions

Only the `main` branch and the latest
[GitHub release](https://github.com/darg-labs/waremax/releases) are supported.
Security fixes land on `main` first; please reproduce issues against the
latest `main` before reporting.

## Reporting a vulnerability

Report vulnerabilities privately through
[GitHub private vulnerability reporting](https://github.com/darg-labs/waremax/security/advisories/new).
Do not include vulnerability details in public issues, pull requests or discussions.

Please include:

- a description of the vulnerability and the affected component (simulator core,
  CLI, Python bindings, REST/WebSocket API, LLM-agent integrations, frontends)
- steps to reproduce, ideally with a minimal scenario file
- the potential impact
- a suggested fix, if you have one

We will acknowledge the report on the advisory thread, keep you updated while we
investigate, and credit you in the published advisory unless you prefer to remain
anonymous.

## Scope

In scope:

- the WareMax simulation engine, CLI and configuration parsing
- the Python bindings (`waremax-gym`) and the integrations under `integrations/`
- the REST/WebSocket API server and the frontends in this repository
- dependencies pinned by this repository's lockfiles

Out of scope:

- vulnerabilities in upstream dependencies themselves (please report those upstream;
  we will still bump affected pins here)
- third-party services and integrations not maintained in this repository

## Safe use

- Treat scenario files from untrusted sources as untrusted input, and validate them
  with `waremax validate` before running.
- The API server and the OpenEnv server in `integrations/openenv/` are research tools
  with no authentication. Do not expose them on a public network.

## Disclosure

We follow coordinated disclosure: a report is received privately, we investigate and
prepare a fix, the fix lands with a GitHub security advisory, and details are made
public after users have had time to update.
