manifest {
    apiVersion = 2,
    name = "Boss Duo Tank-and-DPS Strategist",
    version = "1.0.0",
    author = "raid-ai",
    description = "Assigns tank vs DPS roles on a team, locks quest gear, and hands off lead on ripcord flee.",
    category = "Strategist",
    tags = { "l2", "team", "boss", "neural-combat" },
    settings = {
        team = { type = "string", default = "alice,bob", label = "Duo roster" },
        requiredHelm = { type = "string", default = "Rune full helm", label = "Tank helm" },
    },
    capabilities = {},
}

local phase = "FORM_TEAM"
local roleTag = "DPS"
local teamSignal = "none"
local kills = 0

return {
    tick = function(api: Api)
        api.team.join({ "alice", "bob" })
        local st = api.team.state()
        if st ~= nil and st.isLeader then
            roleTag = "TANK"
        else
            roleTag = "DPS"
        end

        phase = "GEAR_CHECK"
        local helm = api.settings.str("requiredHelm", "Rune full helm")
        if roleTag == "TANK" and api.equipment.count(helm) < 1 then
            api.stop("Tank missing required helm: " .. helm)
        end

        local needSharks = math.max(0, 6 - api.inventory.count("Shark"))
        if needSharks > 0 then
            phase = "RESTOCK"
            api.acquire("Shark", needSharks, { method = "bank" })
        end

        api.team.signal("role_ready", roleTag, { scope = "member" })
        local live = api.team.get("phase", "team")
        teamSignal = if type(live) == "string" then live else "standby"

        phase = "BOSS_FIGHT"
        local res = api.combat.neural({
            policy = "pve",
            stochastic = true,
            temperature = 0.9,
            stopOnNpcDead = 1158,
            maxTicks = 500,
            fleeHpPct = 30,
            fleeOutOfPrayer = true,
            emergencyHp = 24,
            lockEquipSwitches = true,
        })
        if res.outcome == "target_npc_dead" then
            kills += 1
            api.team.signal("phase", "loot", { scope = "team", latch = false })
            phase = "LOOT"
            api.stop("Boss down by " .. roleTag)
        elseif res.outcome == "flee" then
            phase = "HANDOFF"
            api.team.lead()
            api.stop("Handed off lead after flee: " .. (res.reason or "ripcord"))
        else
            api.stop("Boss session ended: " .. res.outcome)
        end
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(15, 23, 42, 0.9)"
        ctx:fillRect(10, 10, 260, 74)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#c084fc"
        ctx:fillText(string.format("Boss Duo [%s] (%s)", phase, roleTag), 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText(string.format("Signal:%s | Kills:%d", teamSignal, kills), 18, 52)
    end,
    onStop = function(reason: string)
        api.log("Boss Duo stopped:", reason, "role=" .. roleTag, "kills=" .. tostring(kills))
    end,
}
