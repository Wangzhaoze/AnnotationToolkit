import { Component, type ReactNode } from "react";
import { tr } from "./lib/i18n";

/** Keeps one failing panel from blanking the whole workspace. */
export default class ErrorBoundary extends Component<{ name: string; children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error) {
    console.error(`[${this.props.name}]`, error);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="empty">
        <b>{tr("err.panel", { name: this.props.name })}</b>
        <span className="muted mono" style={{ fontSize: 11 }}>{this.state.error.message}</span>
        <button className="btn sm" onClick={() => this.setState({ error: null })}>{tr("err.reload")}</button>
      </div>
    );
  }
}
