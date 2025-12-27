import { COOKIE_NAME } from "@shared/const";
import { getSessionCookieOptions } from "./_core/cookies";
import { systemRouter } from "./_core/systemRouter";
import { publicProcedure, router, protectedProcedure } from "./_core/trpc";
import { z } from "zod";
import { 
  createThreatDetection, 
  getThreatDetections, 
  getThreatDetectionsByType,
  createNetworkFlow,
  getNetworkFlows,
  getModelMetrics,
  upsertModelMetrics,
  createAttackScenario,
  getAttackScenarios,
  updateAttackScenario,
  getAttackTypeStats,
  upsertAttackTypeStat
} from "./db";
import { TRPCError } from "@trpc/server";

/**
 * Threat Detection Router
 * Handles real-time threat detection simulation and retrieval
 */
const threatRouter = router({
  // Get recent threat detections
  getRecent: publicProcedure
    .input(z.object({ limit: z.number().min(1).max(1000).default(100) }))
    .query(async ({ input }) => {
      try {
        return await getThreatDetections(input.limit);
      } catch (error) {
        throw new TRPCError({
          code: "INTERNAL_SERVER_ERROR",
          message: "Failed to fetch threat detections",
        });
      }
    }),

  // Get threats by attack type
  getByType: publicProcedure
    .input(z.object({ 
      attackType: z.string(),
      limit: z.number().min(1).max(500).default(50)
    }))
    .query(async ({ input }) => {
      try {
        return await getThreatDetectionsByType(input.attackType, input.limit);
      } catch (error) {
        throw new TRPCError({
          code: "INTERNAL_SERVER_ERROR",
          message: "Failed to fetch threats by type",
        });
      }
    }),

  // Create a threat detection (simulated)
  create: publicProcedure
    .input(z.object({
      attackType: z.enum(["DDoS", "DoS", "BruteForce", "WebAttack", "Infiltration", "Botnet", "Normal"]),
      sourceIp: z.string(),
      destinationIp: z.string(),
      sourcePort: z.number().int().min(1).max(65535).optional(),
      destinationPort: z.number().int().min(1).max(65535).optional(),
      protocol: z.enum(["TCP", "UDP", "ICMP"]).optional(),
      modelUsed: z.enum(["CNN", "LSTM", "Hybrid"]),
      confidence: z.number().int().min(0).max(100),
      isDetected: z.boolean(),
      duration: z.number().int().optional(),
      bytesTransferred: z.number().int().optional(),
    }))
    .mutation(async ({ input }) => {
      try {
        return await createThreatDetection({
          attackType: input.attackType,
          sourceIp: input.sourceIp,
          destinationIp: input.destinationIp,
          sourcePort: input.sourcePort,
          destinationPort: input.destinationPort,
          protocol: input.protocol,
          modelUsed: input.modelUsed,
          confidence: input.confidence,
          isDetected: input.isDetected ? 1 : 0,
          duration: input.duration,
          bytesTransferred: input.bytesTransferred,
        });
      } catch (error) {
        throw new TRPCError({
          code: "INTERNAL_SERVER_ERROR",
          message: "Failed to create threat detection",
        });
      }
    }),
});

/**
 * Network Flow Router
 * Handles network flow data management
 */
const flowRouter = router({
  // Get recent network flows
  getRecent: publicProcedure
    .input(z.object({ limit: z.number().min(1).max(1000).default(100) }))
    .query(async ({ input }) => {
      try {
        return await getNetworkFlows(input.limit);
      } catch (error) {
        throw new TRPCError({
          code: "INTERNAL_SERVER_ERROR",
          message: "Failed to fetch network flows",
        });
      }
    }),

  // Create a network flow
  create: publicProcedure
    .input(z.object({
      flowId: z.string(),
      sourceIp: z.string(),
      destinationIp: z.string(),
      sourcePort: z.number().int().min(1).max(65535),
      destinationPort: z.number().int().min(1).max(65535),
      protocol: z.enum(["TCP", "UDP", "ICMP"]),
      duration: z.number().int(),
      bytesSent: z.number().int(),
      bytesReceived: z.number().int(),
      packetsForward: z.number().int(),
      packetsBackward: z.number().int(),
      label: z.string(),
    }))
    .mutation(async ({ input }) => {
      try {
        return await createNetworkFlow(input);
      } catch (error) {
        throw new TRPCError({
          code: "INTERNAL_SERVER_ERROR",
          message: "Failed to create network flow",
        });
      }
    }),
});

/**
 * Model Metrics Router
 * Handles model performance metrics
 */
const metricsRouter = router({
  // Get model metrics
  getMetrics: publicProcedure
    .input(z.object({
      modelName: z.enum(["CNN", "LSTM", "Hybrid"]).optional(),
      datasetName: z.enum(["NSL-KDD", "CICIDS2017"]).optional(),
    }))
    .query(async ({ input }) => {
      try {
        return await getModelMetrics(input.modelName, input.datasetName);
      } catch (error) {
        throw new TRPCError({
          code: "INTERNAL_SERVER_ERROR",
          message: "Failed to fetch model metrics",
        });
      }
    }),

  // Upsert model metrics
  upsert: publicProcedure
    .input(z.object({
      modelName: z.enum(["CNN", "LSTM", "Hybrid"]),
      datasetName: z.enum(["NSL-KDD", "CICIDS2017"]),
      accuracy: z.number().int().min(0).max(100),
      precision: z.number().int().min(0).max(100),
      recall: z.number().int().min(0).max(100),
      f1Score: z.number().int().min(0).max(100),
      aucRoc: z.number().int().min(0).max(100),
      falsePositiveRate: z.number().int().min(0).max(100),
      truePositiveRate: z.number().int().min(0).max(100),
      totalSamples: z.number().int(),
    }))
    .mutation(async ({ input }) => {
      try {
        return await upsertModelMetrics(input);
      } catch (error) {
        throw new TRPCError({
          code: "INTERNAL_SERVER_ERROR",
          message: "Failed to upsert model metrics",
        });
      }
    }),
});

/**
 * Attack Scenario Router
 * Handles attack scenario simulation
 */
const scenarioRouter = router({
  // Get attack scenarios
  getScenarios: publicProcedure
    .input(z.object({ limit: z.number().min(1).max(500).default(50) }))
    .query(async ({ input }) => {
      try {
        return await getAttackScenarios(input.limit);
      } catch (error) {
        throw new TRPCError({
          code: "INTERNAL_SERVER_ERROR",
          message: "Failed to fetch attack scenarios",
        });
      }
    }),

  // Create attack scenario
  create: publicProcedure
    .input(z.object({
      scenarioId: z.string(),
      attackType: z.enum(["DDoS", "DoS", "BruteForce", "WebAttack", "Infiltration", "Botnet"]),
      duration: z.number().int().min(1),
      intensity: z.enum(["low", "medium", "high"]),
    }))
    .mutation(async ({ input }) => {
      try {
        return await createAttackScenario({
          scenarioId: input.scenarioId,
          attackType: input.attackType,
          duration: input.duration,
          intensity: input.intensity,
          status: "pending",
          totalFlows: 0,
          detectedFlows: 0,
        });
      } catch (error) {
        throw new TRPCError({
          code: "INTERNAL_SERVER_ERROR",
          message: "Failed to create attack scenario",
        });
      }
    }),

  // Update scenario status
  updateStatus: publicProcedure
    .input(z.object({
      scenarioId: z.string(),
      status: z.enum(["pending", "running", "completed"]),
      totalFlows: z.number().int().optional(),
      detectedFlows: z.number().int().optional(),
    }))
    .mutation(async ({ input }) => {
      try {
        return await updateAttackScenario(input.scenarioId, {
          status: input.status,
          totalFlows: input.totalFlows,
          detectedFlows: input.detectedFlows,
          endTime: input.status === "completed" ? new Date() : undefined,
        });
      } catch (error) {
        throw new TRPCError({
          code: "INTERNAL_SERVER_ERROR",
          message: "Failed to update attack scenario",
        });
      }
    }),
});

/**
 * Statistics Router
 * Handles aggregated statistics
 */
const statsRouter = router({
  // Get attack type statistics
  getAttackStats: publicProcedure.query(async () => {
    try {
      return await getAttackTypeStats();
    } catch (error) {
      throw new TRPCError({
        code: "INTERNAL_SERVER_ERROR",
        message: "Failed to fetch attack statistics",
      });
    }
  }),

  // Update attack type statistics
  updateAttackStat: publicProcedure
    .input(z.object({
      attackType: z.string(),
      totalDetected: z.number().int(),
      detectionRate: z.number().int().min(0).max(100),
      falsePositiveRate: z.number().int().min(0).max(100),
      averageConfidence: z.number().int().min(0).max(100),
    }))
    .mutation(async ({ input }) => {
      try {
        return await upsertAttackTypeStat(input);
      } catch (error) {
        throw new TRPCError({
          code: "INTERNAL_SERVER_ERROR",
          message: "Failed to update attack statistics",
        });
      }
    }),
});

/**
 * Simulation Router
 * Handles IDS simulation and data generation
 */
const simulationRouter = router({
  // Generate random threat detection
  generateThreat: publicProcedure
    .input(z.object({
      modelName: z.enum(["CNN", "LSTM", "Hybrid"]).default("Hybrid"),
    }))
    .mutation(async ({ input }) => {
      const attackTypes = ["DDoS", "DoS", "BruteForce", "WebAttack", "Infiltration", "Botnet", "Normal"];
      const protocols = ["TCP", "UDP", "ICMP"];
      
      const randomAttack = attackTypes[Math.floor(Math.random() * attackTypes.length)];
      const randomProtocol = protocols[Math.floor(Math.random() * protocols.length)];
      const isAttack = randomAttack !== "Normal";
      
      // Hybrid model has higher accuracy
      let confidence = Math.floor(Math.random() * 30) + 70; // 70-100
      if (input.modelName === "CNN") {
        confidence = Math.floor(Math.random() * 35) + 65; // 65-100
      } else if (input.modelName === "LSTM") {
        confidence = Math.floor(Math.random() * 35) + 62; // 62-100
      }
      
      const sourceIp = `192.168.${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}`;
      const destIp = `10.0.${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}`;
      
      return await createThreatDetection({
        attackType: randomAttack as any,
        sourceIp,
        destinationIp: destIp,
        sourcePort: Math.floor(Math.random() * 65535),
        destinationPort: Math.floor(Math.random() * 65535),
        protocol: randomProtocol as any,
        modelUsed: input.modelName,
        confidence,
        isDetected: isAttack ? 1 : 0,
        duration: Math.floor(Math.random() * 10000) + 100,
        bytesTransferred: Math.floor(Math.random() * 1000000),
      });
    }),

  // Generate multiple threats for demo
  generateBatch: publicProcedure
    .input(z.object({
      count: z.number().int().min(1).max(100).default(10),
      modelName: z.enum(["CNN", "LSTM", "Hybrid"]).default("Hybrid"),
    }))
    .mutation(async ({ input }) => {
      const results: any[] = [];
      for (let i = 0; i < input.count; i++) {
        // Generate threats directly without circular reference
        const attackTypes = ["DDoS", "DoS", "BruteForce", "WebAttack", "Infiltration", "Botnet", "Normal"];
        const protocols = ["TCP", "UDP", "ICMP"];
        const randomAttack = attackTypes[Math.floor(Math.random() * attackTypes.length)];
        const randomProtocol = protocols[Math.floor(Math.random() * protocols.length)];
        const isAttack = randomAttack !== "Normal";
        
        let confidence = Math.floor(Math.random() * 30) + 70;
        if (input.modelName === "CNN") {
          confidence = Math.floor(Math.random() * 35) + 65;
        } else if (input.modelName === "LSTM") {
          confidence = Math.floor(Math.random() * 35) + 62;
        }
        
        const sourceIp = `192.168.${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}`;
        const destIp = `10.0.${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}`;
        
        const result = await createThreatDetection({
          attackType: randomAttack as any,
          sourceIp,
          destinationIp: destIp,
          sourcePort: Math.floor(Math.random() * 65535),
          destinationPort: Math.floor(Math.random() * 65535),
          protocol: randomProtocol as any,
          modelUsed: input.modelName,
          confidence,
          isDetected: isAttack ? 1 : 0,
          duration: Math.floor(Math.random() * 10000) + 100,
          bytesTransferred: Math.floor(Math.random() * 1000000),
        });
        results.push(result);
        await new Promise(resolve => setTimeout(resolve, 10));
      }
      return results;
    })
});

export const appRouter = router({
  system: systemRouter,

  auth: router({
    me: publicProcedure.query(opts => opts.ctx.user),
    logout: publicProcedure.mutation(({ ctx }) => {
      const cookieOptions = getSessionCookieOptions(ctx.req);
      ctx.res.clearCookie(COOKIE_NAME, { ...cookieOptions, maxAge: -1 });
      return {
        success: true,
      } as const;
    }),
  }),

  // IDS Feature Routers
  threat: threatRouter,
  flow: flowRouter,
  metrics: metricsRouter,
  scenario: scenarioRouter,
  stats: statsRouter,
  simulation: simulationRouter,
});

export type AppRouter = typeof appRouter;

