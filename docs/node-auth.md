# Hospital identity in the HTTP demo

Set a distinct HARMONIFL_NODE_TOKEN in each worker environment. Put the matching
token beside that hospital's URL in the coordinator's private nodes file. Restrict
access to this file, keep it outside Git, and rotate credentials after a demo.
The CLI refuses non-loopback binds with no token. The token authenticates a
caller who knows the secret. It does not encrypt the channel or identify a
hospital to the coordinator. Keep plain HTTP on an isolated synthetic network.
Real deployments need authenticated transport such as mutual TLS, certificate
lifecycle management and an independent authorization review.
