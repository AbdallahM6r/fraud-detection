import { eq, desc, and } from "drizzle-orm";
import { drizzle } from "drizzle-orm/mysql2";
import { InsertUser, users, threatDetections, InsertThreatDetection, networkFlows, InsertNetworkFlow, modelMetrics, InsertModelMetric, attackScenarios, InsertAttackScenario, attackTypeStats, InsertAttackTypeStat } from "../drizzle/schema";
import { ENV } from './_core/env';

let _db: ReturnType<typeof drizzle> | null = null;

// Lazily create the drizzle instance so local tooling can run without a DB.
export async function getDb() {
  if (!_db && process.env.DATABASE_URL) {
    try {
      _db = drizzle(process.env.DATABASE_URL);
    } catch (error) {
      console.warn("[Database] Failed to connect:", error);
      _db = null;
    }
  }
  return _db;
}

export async function upsertUser(user: InsertUser): Promise<void> {
  if (!user.openId) {
    throw new Error("User openId is required for upsert");
  }

  const db = await getDb();
  if (!db) {
    console.warn("[Database] Cannot upsert user: database not available");
    return;
  }

  try {
    const values: InsertUser = {
      openId: user.openId,
    };
    const updateSet: Record<string, unknown> = {};

    const textFields = ["name", "email", "loginMethod"] as const;
    type TextField = (typeof textFields)[number];

    const assignNullable = (field: TextField) => {
      const value = user[field];
      if (value === undefined) return;
      const normalized = value ?? null;
      values[field] = normalized;
      updateSet[field] = normalized;
    };

    textFields.forEach(assignNullable);

    if (user.lastSignedIn !== undefined) {
      values.lastSignedIn = user.lastSignedIn;
      updateSet.lastSignedIn = user.lastSignedIn;
    }
    if (user.role !== undefined) {
      values.role = user.role;
      updateSet.role = user.role;
    } else if (user.openId === ENV.ownerId) {
      values.role = 'admin';
      updateSet.role = 'admin';
    }

    if (!values.lastSignedIn) {
      values.lastSignedIn = new Date();
    }

    if (Object.keys(updateSet).length === 0) {
      updateSet.lastSignedIn = new Date();
    }

    await db.insert(users).values(values).onDuplicateKeyUpdate({
      set: updateSet,
    });
  } catch (error) {
    console.error("[Database] Failed to upsert user:", error);
    throw error;
  }
}

export async function getUser(openId: string) {
  const db = await getDb();
  if (!db) {
    console.warn("[Database] Cannot get user: database not available");
    return undefined;
  }

  const result = await db.select().from(users).where(eq(users.openId, openId)).limit(1);

  return result.length > 0 ? result[0] : undefined;
}

/**
 * Threat Detection Queries
 */
export async function createThreatDetection(detection: InsertThreatDetection) {
  const db = await getDb();
  if (!db) throw new Error("Database not available");
  
  const result = await db.insert(threatDetections).values(detection);
  return result;
}

export async function getThreatDetections(limit: number = 100) {
  const db = await getDb();
  if (!db) throw new Error("Database not available");
  
  return await db.select()
    .from(threatDetections)
    .orderBy((t) => desc(t.timestamp))
    .limit(limit);
}

export async function getThreatDetectionsByType(attackType: string, limit: number = 50) {
  const db = await getDb();
  if (!db) throw new Error("Database not available");
  
  return await db.select()
    .from(threatDetections)
    .where(eq(threatDetections.attackType, attackType))
    .orderBy((t) => desc(t.timestamp))
    .limit(limit);
}

/**
 * Network Flow Queries
 */
export async function createNetworkFlow(flow: InsertNetworkFlow) {
  const db = await getDb();
  if (!db) throw new Error("Database not available");
  
  return await db.insert(networkFlows).values(flow);
}

export async function getNetworkFlows(limit: number = 100) {
  const db = await getDb();
  if (!db) throw new Error("Database not available");
  
  return await db.select()
    .from(networkFlows)
    .orderBy((f) => desc(f.timestamp))
    .limit(limit);
}

/**
 * Model Metrics Queries
 */
export async function upsertModelMetrics(metrics: InsertModelMetric) {
  const db = await getDb();
  if (!db) throw new Error("Database not available");
  
  return await db.insert(modelMetrics)
    .values(metrics)
    .onDuplicateKeyUpdate({
      set: metrics,
    });
}

export async function getModelMetrics(modelName?: string, datasetName?: string) {
  const db = await getDb();
  if (!db) throw new Error("Database not available");
  
  if (modelName && datasetName) {
    return await db.select()
      .from(modelMetrics)
      .where(and(eq(modelMetrics.modelName, modelName), eq(modelMetrics.datasetName, datasetName)));
  } else if (modelName) {
    return await db.select()
      .from(modelMetrics)
      .where(eq(modelMetrics.modelName, modelName));
  } else if (datasetName) {
    return await db.select()
      .from(modelMetrics)
      .where(eq(modelMetrics.datasetName, datasetName));
  } else {
    return await db.select().from(modelMetrics);
  }
}

/**
 * Attack Scenario Queries
 */
export async function createAttackScenario(scenario: InsertAttackScenario) {
  const db = await getDb();
  if (!db) throw new Error("Database not available");
  
  return await db.insert(attackScenarios).values(scenario);
}

export async function getAttackScenarios(limit: number = 50) {
  const db = await getDb();
  if (!db) throw new Error("Database not available");
  
  return await db.select()
    .from(attackScenarios)
    .orderBy((s) => desc(s.createdAt))
    .limit(limit);
}

export async function updateAttackScenario(scenarioId: string, updates: Partial<InsertAttackScenario>) {
  const db = await getDb();
  if (!db) throw new Error("Database not available");
  
  return await db.update(attackScenarios)
    .set(updates)
    .where(eq(attackScenarios.scenarioId, scenarioId));
}

/**
 * Attack Type Statistics Queries
 */
export async function upsertAttackTypeStat(stat: InsertAttackTypeStat) {
  const db = await getDb();
  if (!db) throw new Error("Database not available");
  
  return await db.insert(attackTypeStats)
    .values(stat)
    .onDuplicateKeyUpdate({
      set: stat,
    });
}

export async function getAttackTypeStats() {
  const db = await getDb();
  if (!db) throw new Error("Database not available");
  
  return await db.select().from(attackTypeStats);
}


