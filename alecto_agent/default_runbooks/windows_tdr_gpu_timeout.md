---
name: Windows TDR GPU timeout
event_types: [PROCESS_CRASHED, TIMEOUT]
keywords: [TDR, timeout, DXGI_ERROR_DEVICE_REMOVED, GPU reset, driver reset]
---

Compare the incident timestamp with Windows display driver reset events. Reduce
kernel duration, batch size, or GPU residency if the workload trips TDR.

