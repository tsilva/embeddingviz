import { SAMPLE_SNIPPETS } from "../samples";
import {
  Brain,
  CloudFog,
  CloudRain,
  CookingPot,
  Cpu,
  Croissant,
  Layers,
  Leaf,
  Mountain,
  Sprout,
  TreePine,
  Wind,
  type LucideIcon,
} from "lucide-react";

type SampleLabel = { name: string; icon: LucideIcon; color: string };

const styles = {
  weather: { icon: CloudRain, color: "#00b9a5" },
  trails: { icon: Mountain, color: "#007aff" },
  ai: { icon: Brain, color: "#f32665" },
  cooking: { icon: CookingPot, color: "#ff9500" },
};

const icons: Record<string, LucideIcon> = {
  s2: Wind,
  s3: CloudFog,
  s4: TreePine,
  s5: Leaf,
  s8: Cpu,
  s9: Layers,
  s11: Croissant,
  s12: Sprout,
};

const labels = new Map<string, SampleLabel>(
  SAMPLE_SNIPPETS.map(({ id, name, topic }) => {
    const { icon, color } = styles[topic];
    return [id, { name, icon: icons[id] ?? icon, color }];
  }),
);

export function sampleLabel(inputId?: string): SampleLabel | undefined {
  return inputId ? labels.get(inputId) : undefined;
}
