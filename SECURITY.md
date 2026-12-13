# Security policy

## Supported version

Security fixes target the latest release and the `main` branch.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability. Use GitHub's private
security-advisory flow for this repository so the report can be investigated
before details are disclosed.

Do not include API keys, model credentials, private review data, or other
secrets in a report.

## Runtime boundary

Local AI Agent runs Chroma in embedded, process-local mode. It does not start
or expose a Chroma HTTP server. Ollama is expected to bind to localhost unless
the operator deliberately configures a different endpoint.

Treat imported CSV files and model output as untrusted. The application parses
CSV data, validates its schema, escapes it into structured documents, validates
model citations against retrieved source IDs, and does not execute model or CSV
content as code.

## Accepted dependency advisories

CI ignores the following findings, each scoped as described below. Every other
known vulnerability still fails CI. The locked dependencies are refreshed
whenever a fixed release is available within the declared constraints.

### Chroma HTTP server (embedded mode only)

CI ignores **CVE-2026-45829 / PYSEC-2026-311**, **PYSEC-2026-3813**
(CVE-2026-45830), **PYSEC-2026-3814** (CVE-2026-45833), and
**PYSEC-2026-3815** (CVE-2026-45831) for `chromadb`. All four apply to
Chroma's HTTP server: an unauthenticated collection endpoint accepting
`trust_remote_code=true`, missing authorization validation across
tenants/databases/collections, code injection via a malicious model
repository on the collection endpoint, and a tenant-blind RBAC provider.
This application uses embedded Chroma in-process, starts no server, configures
no tenants or RBAC, and never accepts remote Chroma endpoints, so none of
these attack surfaces exist in this deployment. As of the last audit refresh,
pip-audit reports no fixed release for any of them.

### orjson (no fixed release; inputs this application does not construct)

CI ignores **PYSEC-2026-4403** (CVE-2026-111182), **PYSEC-2026-4404**
(CVE-2026-111186), **PYSEC-2026-4405** (CVE-2026-111189), and
**PYSEC-2026-4406** (CVE-2026-120506) for `orjson`, a transitive dependency
used by Chroma for local serialization. The advisories require, respectively:
attacker-supplied JSON documents with hash-colliding keys parsed by the
application, attacker-controlled list/tuple contents triggering a serializer
buffer overrun, a released `memoryview` passed to `orjson.loads()`, or
attacker-constructed nested arrays passed to `orjson.dumps()`. This
application never calls orjson directly, passes no memoryviews, and does not
build nested JSON structures from untrusted input; its inputs are local CSV
files parsed/validated by the schema gate and responses from the operator's
own Ollama endpoint. No fixed release is listed for these advisories.

These are scoped risk acceptances, not claims that the dependencies are
generally safe. Each exception must be removed when either:

1. a fixed compatible release becomes available; or
2. the deployment changes to expose the relevant surface (a Chroma server or
   remote Chroma endpoint, or orjson parsing of attacker-controlled JSON
   documents constructed by this application).

The dependency audit still fails CI for every other known vulnerability.