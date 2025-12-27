import { int, mysqlEnum, mysqlTable, text, timestamp, varchar } from "drizzle-orm/mysql-core";

/**
 * Core user table backing auth flow.
 * Extend this file with additional tables as your product grows.
 * Columns use camelCase to match both database fields and generated types.
 */
export const users = mysqlTable("users", {
  /**
   * Surrogate primary key. Auto-incremented numeric value managed by the database.
   * Use this for relations between tables.
   */there will be a ton of stuation
  id: int("id").autoincrement().primaryKey(),
  /** 
   * Manus OAuth identifier (openId) returned from the OAuth callback. Unique per user.
   * This mirrors the Manus account and should be used for authentication lookups.
   */  
  openId: varchar("openId", { length: 64 }).notNull().unique(),
  name: text("name"),
  email: varchar("email", { length: 320 }),
  loginMethod: varchar("loginMethod", { length: 64 }),
  role: mysqlEnum("role", ["user", "admin"]).default("user").notNull(),
  createdAt: timestamp("createdAt").defaultNow().notNull(),
  updatedAt: timestamp("updatedAt").defaultNow().onUpdateNow().notNull(),
  lastSignedIn: timestamp("lastSignedIn").defaultNow().notNull(),
});

export type User = typeof users.$inferSelect;
export type InsertUser = typeof users.$inferInsert;

/**
 * Threat Detection Records 
 * Stores detected threats from the IDS system 
 */ 
export const threatDetections = mysqlTable("threatDetections", { 
  id: int("id").autoincrement().primaryKey(), 
  timestamp: timestamp("timestamp").defaultNow().notNull(), 
  attackType: varchar("attackType", { length: 64 }).notNull(), // DDoS, DoS, BruteForce, WebAttack, Infiltration, Botnet, Normal
  sourceIp: varchar("sourceIp", { length: 45 }).notNull(),
  destinationIp: varchar("destinationIp", { length: 45 }).notNull(),
  sourcePort: int("sourcePort"),
  destinationPort: int("destinationPort"),
  protocol: varchar("protocol", { length: 10 }), // TCP, UDP, ICMP
  modelUsed: varchar("modelUsed", { length: 64 }).notNull(), // CNN, LSTM, Hybrid
  confidence: int("confidence").notNull(), // 0-100
  isDetected: int("isDetected").notNull(), // 0 or 1 (boolean)
  duration: int("duration"), // milliseconds  
  bytesTransferred: int("bytesTransferred"), 
  createdAt: timestamp("createdAt").defaultNow().notNull(),  
});  

export type ThreatDetection = typeof threatDetections.$inferSelect;
export type InsertThreatDetection = typeof threatDetections.$inferInsert;
/&
/**
 * Network Flows
 * Stores network flow data for analysis
 */
export const networkFlows = mysqlTable("networkFlows", {
  id: int("id").autoincrement().primaryKey(),
  flowId: varchar("flowId", { length: 128 }).notNull().unique(),
  timestamp: timestamp("timestamp").defaultNow().notNull(),
  sourceIp: varchar("sourceIp", { length: 45 }).notNull(),
  destinationIp: varchar("destinationIp", { length: 45 }).notNull(),
  sourcePort: int("sourcePort").notNull(),
  destinationPort: int("destinationPort").notNull(),
  protocol: varchar("protocol", { length: 10 }).notNull(),
  duration: int("duration").notNull(), // milliseconds
  bytesSent: int("bytesSent").notNull(),
  bytesReceived: int("bytesReceived").notNull(),
  packetsForward: int("packetsForward").notNull(),
  packetsBackward: int("packetsBackward").notNull(),
  label: varchar("label", { length: 64 }).notNull(), // Attack type or Normal
  createdAt: timestamp("createdAt").defaultNow().notNull(),
});

export type NetworkFlow = typeof networkFlows.$inferSelect;
export type InsertNetworkFlow = typeof networkFlows.$inferInsert;

/**
 * Model Performance Metrics
 * Stores accuracy, precision, recall, F1-score for each model
 */
export const modelMetrics = mysqlTable("modelMetrics", {
  id: int("id").autoincrement().primaryKey(),
  modelName: varchar("modelName", { length: 64 }).notNull(), // CNN, LSTM, Hybrid
  datasetName: varchar("datasetName", { length: 64 }).notNull(), // NSL-KDD, CICIDS2017
  accuracy: int("accuracy").notNull(), // 0-100
  precision: int("precision").notNull(), // 0-100
  recall: int("recall").notNull(), // 0-100
  f1Score: int("f1Score").notNull(), // 0-100
  aucRoc: int("aucRoc").notNull(), // 0-100
  falsePositiveRate: int("falsePositiveRate").notNull(), // 0-100
  truePositiveRate: int("truePositiveRate").notNull(), // 0-100
  totalSamples: int("totalSamples").notNull(),
  createdAt: timestamp("createdAt").defaultNow().notNull(),
  updatedAt: timestamp("updatedAt").defaultNow().onUpdateNow().notNull(),
});

export type ModelMetric = typeof modelMetrics.$inferSelect;
export type InsertModelMetric = typeof modelMetrics.$inferInsert;

/**
 * Attack Scenarios
 * Stores simulated attack scenarios
 */
export const attackScenarios = mysqlTable("attackScenarios", {
  id: int("id").autoincrement().primaryKey(),
  scenarioId: varchar("scenarioId", { length: 128 }).notNull().unique(),
  attackType: varchar("attackType", { length: 64 }).notNull(),
  duration: int("duration").notNull(), // seconds
  intensity: varchar("intensity", { length: 20 }).notNull(), // low, medium, high
  status: varchar("status", { length: 20 }).notNull(), // pending, running, completed
  totalFlows: int("totalFlows").notNull().default(0),
  detectedFlows: int("detectedFlows").notNull().default(0),
  startTime: timestamp("startTime"),
  endTime: timestamp("endTime"),
  createdAt: timestamp("createdAt").defaultNow().notNull(),
});

export type AttackScenario = typeof attackScenarios.$inferSelect;
export type InsertAttackScenario = typeof attackScenarios.$inferInsert;

/**
 * Detection Results by Attack Type
 * Aggregated statistics for each attack type
 */
export const attackTypeStats = mysqlTable("attackTypeStats", {
  id: int("id").autoincrement().primaryKey(),
  attackType: varchar("attackType", { length: 64 }).notNull().unique(),
  totalDetected: int("totalDetected").notNull().default(0),
  detectionRate: int("detectionRate").notNull(), // 0-100
  falsePositiveRate: int("falsePositiveRate").notNull(), // 0-100
  averageConfidence: int("averageConfidence").notNull(), // 0-100
  updatedAt: timestamp("updatedAt").defaultNow().onUpdateNow().notNull(),
});

export type AttackTypeStat = typeof attackTypeStats.$inferSelect;
export type InsertAttackTypeStat = typeof attackTypeStats.$inferInsert;