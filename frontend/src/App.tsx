import { useEffect, useState } from "react";
import "./index.css";

import { API } from "./api";
import PlateRecognition from "./PlateRecognition";

import {Setup, Insights, Benchmark, type Options, type Report} from "./Insights";

interface Job {
  camera?: string;
  id: string;
  video_id: string;
  video_name: string;
  status: string;
  progress: number;
  message: string;
  created_at: string;
  summary?: Report & {
    total_crossings?: number;
    frames_processed?: number;
    frames_analyzed?: number;
    analysis_fps?: number;
    counts_by_direction?: Record<string, number>;
    duration_seconds?: number;
    counts_by_class?: Record<string, number>;
    last_traffic_snapshot?: {
      active_vehicles?: number;
      congestion_level?: string;
      active_by_class?: Record<string, number>;
    };
  } | null;
  error?: string;
  error_type?: string;
}

interface Statistics {
  total_jobs: number;
  completed_jobs: number;
  processing_jobs: number;
  queued_jobs: number;
  failed_jobs: number;
}

const emptyStats: Statistics = {
  total_jobs: 0,
  completed_jobs: 0,
  processing_jobs: 0,
  queued_jobs: 0,
  failed_jobs: 0,
};

async function readResponse(response: Response) {
  const text = await response.text();

  try {
    return text ? JSON.parse(text) : {};
  } catch {
    return { detail: text || "Invalid server response" };
  }
}

function App() {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [stats, setStats] = useState<Statistics>(emptyStats);

  const [selectedJob, setSelectedJob] = useState<Job | null>(null);
  const [clips, setClips] = useState<{file:File; options:Options}[]>([]);
  const [uploading, setUploading] = useState(false);
  const [message, setMessage] = useState("");
  const [activePage, setActivePage] = useState("overview");

  async function loadDashboard() {
    try {
      const response = await fetch(`${API}/api/jobs`);

      if (!response.ok) {
        throw new Error("Could not load jobs.");
      }

      const data = await readResponse(response);
      const jobsData: Job[] = Array.isArray(data)
        ? data
        : Array.isArray(data.jobs)
          ? data.jobs
          : [];

      setJobs(jobsData);

      setStats({
        total_jobs: jobsData.length,
        completed_jobs: jobsData.filter(
          (job) => job.status === "completed"
        ).length,
        processing_jobs: jobsData.filter(
          (job) => job.status === "processing"
        ).length,
        queued_jobs: jobsData.filter(
          (job) => job.status === "queued"
        ).length,
        failed_jobs: jobsData.filter(
          (job) => job.status === "failed"
        ).length,
      });
    } catch (error) {
      setMessage(
        error instanceof Error
          ? error.message
          : "Backend connection unavailable."
      );
    }
  }

  useEffect(() => {
    loadDashboard();

    const interval = window.setInterval(loadDashboard, 3000);

    return () => window.clearInterval(interval);
  }, []);

  useEffect(() => {
    if (!selectedJob?.id) return;

    if (
      selectedJob.status === "completed" ||
      selectedJob.status === "failed"
    ) {
      return;
    }

    let active = true;

    async function refreshSelectedJob() {
      try {
        const response = await fetch(
          `${API}/api/jobs/${selectedJob!.id}`
        );

        if (!response.ok) return;

        const updatedJob: Job = await readResponse(response);

        if (active) {
          setSelectedJob(updatedJob);
        }
      } catch {
        // Keep the last available job information.
      }
    }

    refreshSelectedJob();

    const interval = window.setInterval(
      refreshSelectedJob,
      2000
    );

    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, [selectedJob?.id, selectedJob?.status]);

  async function uploadVideo() {
    if (!clips.length) {
      setMessage("Please select a video first.");
      return;
    }

    setUploading(true);
    setMessage("");

    try {
      for (const {file,options} of clips) {
      // Step 1: Upload the video.
      const formData = new FormData();
      formData.append("file", file);

      const uploadResponse = await fetch(
        `${API}/api/videos/upload`,
        {
          method: "POST",
          body: formData,
        }
      );

      const uploaded = await readResponse(uploadResponse);

      if (!uploadResponse.ok) {
        throw new Error(
          uploaded.detail || "Video upload failed."
        );
      }

      if (!uploaded.id) {
        throw new Error("The server did not return a video ID.");
      }

      // Step 2: Create an analysis job.
      const jobResponse = await fetch(`${API}/api/jobs`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          video_id: uploaded.id, ...options,
        }),
      });

      const createdJob = await readResponse(jobResponse);

      if (!jobResponse.ok) {
        throw new Error(
          typeof createdJob.detail === "string" ? createdJob.detail : "Check the camera name, dimensions and corner order."
        );
      }

      setSelectedJob(createdJob);
      setClips(remaining=>remaining.slice(1));
      }
      setActivePage(clips.length===1?"details":"videos");
      setMessage("Camera jobs submitted.");

      await loadDashboard();
    } catch (error) {
      setMessage(
        error instanceof Error
          ? error.message
          : "Upload failed."
      );
    } finally {
      setUploading(false);
    }
  }

  function openJob(job: Job) {
    setSelectedJob(job);
    setActivePage("details");
    setMessage("");
  }

  const navigation = [
    { id: "plates", label: "Plate Recognition", icon: "▤" },
    { id: "overview", label: "Overview", icon: "◉" },
    { id: "videos", label: "Video Management", icon: "▣" },
  ];

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">TB</div>
          <div>
            <h2>TrafficBrain</h2>
            <span>INTELLIGENCE PLATFORM</span>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav>
          {navigation.map((item) => (
            <button
              key={item.id}
              className={`nav-item ${
                activePage === item.id ? "active" : ""
              }`}
              onClick={() => setActivePage(item.id)}
            >
              <span className="nav-icon">{item.icon}</span>
              {item.label}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="engine-status">
            <span className="status-dot" />
            <div>
              <strong>AI Engine</strong>
              <small>Connected</small>
            </div>
          </div>

          <div className="version">TRAFFICBRAIN AI · v2.0</div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <div className="breadcrumb">
              WORKSPACE <span>/</span> TRAFFICBRAIN
            </div>

            <h1>
              {activePage === "overview"
                ? "Overview"
                : activePage === "videos"
                  ? "Video Management"
                  : activePage === "plates"
                    ? "Plate Recognition"
                    : "Analysis Details"}
            </h1>
          </div>

          <div className="topbar-right">
            <div className="system-indicator">
              <span className="status-dot" />
              System Online
            </div>

            <div className="avatar">TB</div>
          </div>
        </header>

        <div className="content-area">
          {activePage === "plates" && <PlateRecognition />}
          {activePage === "overview" && (
            <>
              <section className="welcome-section">
                <div>
                  <h2>Traffic Intelligence Center</h2>
                  <p>
                    Monitor vehicles, analyze traffic flow and
                    manage AI-powered video processing.
                  </p>
                </div>

                <button
                  className="primary-button"
                  onClick={() => setActivePage("videos")}
                >
                  + New Analysis
                </button>
              </section>

              <section className="stats-grid">
                <StatCard
                  title="Total Videos"
                  value={stats.total_jobs}
                  icon="▣"
                  color="blue"
                />

                <StatCard
                  title="Completed"
                  value={stats.completed_jobs}
                  icon="✓"
                  color="green"
                />

                <StatCard
                  title="Processing"
                  value={stats.processing_jobs + stats.queued_jobs}
                  icon="◷"
                  color="purple"
                />

                <StatCard
                  title="Failed"
                  value={stats.failed_jobs}
                  icon="!"
                  color="red"
                />
              </section>

              <Benchmark/>
              <section className="panel">
                <div className="panel-header">
                  <div>
                    <h3>Recent Analyses</h3>
                    <p>Your latest video processing jobs</p>
                  </div>

                  <button
                    className="secondary-button"
                    onClick={() => setActivePage("videos")}
                  >
                    View All
                  </button>
                </div>

                <JobTable
                  jobs={jobs.slice(0, 5)}
                  onOpen={openJob}
                />
              </section>
            </>
          )}

          {activePage === "videos" && (
            <>
              <section className="welcome-section">
                <div>
                  <h2>Video Management</h2>
                  <p>
                    Upload traffic footage and start AI analysis.
                  </p>
                </div>
              </section>

              <section className="upload-panel">
                <div className="upload-icon">↑</div>

                <h3>Upload Traffic Video</h3>

                <p>
                  Select an MP4, AVI, MOV or MKV video file.
                </p>

                <label className="file-picker">
                  <input
                    type="file" multiple disabled={uploading}
                    accept=".mp4,.avi,.mov,.mkv"
                    onChange={(event) =>
                      setClips(Array.from(event.target.files || []).map((file,i)=>({
                        file,options:{camera:"Camera "+(i+1),line_ratio:.5}
                      })))
                    }
                  />

                  {clips.length ? clips.length+" selected" : "Choose camera videos"}
                </label>

                {clips.map(({file,options},i)=><div key={file.name+i}>
                  <strong>{file.name}</strong>
                  <Setup file={file} options={options} change={value=>setClips(old=>old.map((item,k)=>k===i?{...item,options:value}:item))}/>
                </div>)}
                <button
                  className="primary-button upload-button"
                  onClick={uploadVideo}
                  disabled={!clips.length || uploading || clips.some(({options:o})=>!o.camera.trim() ||
                    (o.calibration && (o.calibration.points.length!==4 || o.calibration.width_m<=0 || o.calibration.length_m<=0)))}
                >
                  {uploading ? "Uploading..." : "Start Analysis"}
                </button>

                {message && (
                  <div className="message">{message}</div>
                )}
              </section>

              <section className="panel">
                <div className="panel-header">
                  <div>
                    <h3>All Videos</h3>
                    <p>Processing history</p>
                  </div>
                </div>

                <JobTable jobs={jobs} onOpen={openJob} />
              </section>
            </>
          )}

          {activePage === "details" && selectedJob && (
            <section className="panel details-panel">
              <button
                className="back-button"
                onClick={() => setActivePage("videos")}
              >
                ← Back to videos
              </button>

              <h2>{selectedJob.camera} · {selectedJob.video_name}</h2>

              <div className="detail-status">
                <StatusBadge status={selectedJob.status} />
                <span>{selectedJob.message}</span>
              </div>

              {(selectedJob.error || selectedJob.error_type) && (
                <div className="error-box">
                  {selectedJob.error || selectedJob.error_type}
                </div>
              )}

              {(selectedJob.status === "queued" ||
                selectedJob.status === "processing") && (
                <div className="processing-info">
                  <h3>Analysis in progress</h3>
                  <p>
                    {selectedJob.message || "Waiting for processing..."}
                  </p>
                  <p>
                    Progress: {selectedJob.progress ?? 0}%
                  </p>
                </div>
              )}

              {selectedJob.status === "completed" && (
                <>
                  <div className="stats-grid">
                    <StatCard
                      title="Active Vehicles"
                      value={
                        selectedJob.summary?.last_traffic_snapshot
                          ?.active_vehicles ?? 0
                      }
                      icon="🚘"
                      color="green"
                    />

                    <StatCard
                      title="Total Crossings"
                      value={
                        selectedJob.summary?.total_crossings ?? 0
                      }
                      icon="🚗"
                      color="blue"
                    />

                    <StatCard
                      title="Frames Read"
                      value={
                        selectedJob.summary?.frames_processed ?? 0
                      }
                      icon="▤"
                      color="purple"
                    />

                    <StatCard
                      title="Duration (sec)"
                      value={
                        selectedJob.summary?.duration_seconds ?? 0
                      }
                      icon="◷"
                      color="green"
                    />
                  </div>

                  <div className="video-container">
                    <h3>Processed Video</h3>

                    <video
                      controls
                      src={`${API}/api/jobs/${selectedJob.id}/video`}
                    />
                  </div>

                  <a
                    className="download-link"
                    href={`${API}/api/jobs/${selectedJob.id}/events`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    View Traffic Events (JSON)
                  </a>

                  <a
                    className="download-link"
                    href={`${API}/api/jobs/${selectedJob.id}/summary`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    View Analysis Summary (JSON)
                  </a>

                  {selectedJob.summary && <Insights report={selectedJob.summary} id={selectedJob.id}/>}
                  <div className="class-summary">
                    {selectedJob.summary?.frames_analyzed != null && <>
                      <h3>Processing performance</h3>
                      <div className="class-row"><span>Frames analyzed</span>
                        <strong>{selectedJob.summary.frames_analyzed} / {selectedJob.summary.frames_processed}</strong>
                      </div>
                      <div className="class-row"><span>Analysis throughput</span>
                        <strong>{selectedJob.summary.analysis_fps ?? "—"} fps</strong>
                      </div>
                      <h3>Crossings by direction</h3>
                      {Object.entries(selectedJob.summary.counts_by_direction ?? {}).map(([key, count]) =>
                        <div className="class-row" key={key}><span>{key.replace("_to_", " → ")}</span><strong>{count}</strong></div>
                      )}
                    </>}
                    <h3>Crossings by class</h3>
                    {Object.entries(selectedJob.summary?.counts_by_class ?? {}).map(([key, count]) =>
                      <div className="class-row" key={key}><span>{key}</span><strong>{count}</strong></div>
                    )}
                    <h3>Active Vehicles by Class</h3>

                    {Object.entries(
                      selectedJob.summary?.last_traffic_snapshot
                        ?.active_by_class || {}
                    ).map(([name, count]) => (
                      <div className="class-row" key={name}>
                        <span>{name}</span>
                        <strong>{count}</strong>
                      </div>
                    ))}
                  </div>
                </>
              )}

              {selectedJob.status === "failed" && (
                <div className="error-box">
                  Analysis failed. Check the backend logs for details.
                </div>
              )}
            </section>
          )}

          {activePage === "details" && !selectedJob && (
            <section className="panel">
              <h3>No analysis selected</h3>
              <button
                className="back-button"
                onClick={() => setActivePage("videos")}
              >
                Back to videos
              </button>
            </section>
          )}
        </div>
      </main>
    </div>
  );
}

function StatCard({
  title,
  value,
  icon,
  color,
}: {
  title: string;
  value: number;
  icon: string;
  color: string;
}) {
  return (
    <div className="stat-card">
      <div className={`stat-icon ${color}`}>{icon}</div>
      <div>
        <p>{title}</p>
        <h2>{value.toLocaleString()}</h2>
      </div>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  return (
    <span className={`status-badge ${status}`}>
      {status}
    </span>
  );
}

function JobTable({
  jobs,
  onOpen,
}: {
  jobs: Job[];
  onOpen: (job: Job) => void;
}) {
  if (jobs.length === 0) {
    return (
      <div className="empty-state">
        <div>▤</div>
        <h3>No videos yet</h3>
        <p>Upload your first traffic video to get started.</p>
      </div>
    );
  }

  return (
    <div className="table-wrapper">
      <table>
        <thead>
          <tr>
            <th>VIDEO</th>
            <th>STATUS</th>
            <th>DATE</th>
            <th>ACTION</th>
          </tr>
        </thead>

        <tbody>
          {jobs.map((job) => (
            <tr key={job.id}>
              <td>
                <div className="video-name">
                  <span className="video-file-icon">▣</span>
                  {job.camera} · {job.video_name || "Unnamed video"}
                </div>
              </td>

              <td>
                <StatusBadge status={job.status} />
              </td>

              <td>
                {job.created_at
                  ? new Date(job.created_at).toLocaleString()
                  : "-"}
              </td>

              <td>
                <button
                  className="view-button"
                  onClick={() => onOpen(job)}
                >
                  View Details →
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default App;
