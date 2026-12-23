--!nonstrict
manifest {
    apiVersion = 2,
    name = "Full Neural Raid Cycle",
    version = "1.0.0",
    author = "274bot",
    description = "Runs a complete four-account cycle: bank check, role flank, neural boss fight, and leader rotation.",
    category = "Combat",
    tags = { "team", "raid", "bank", "neural-combat", "rotation" },
    settings = {
        policy = { type = "string", default = "pve", label = "Neural policy" },
    },
    capabilities = {},
}

local SQUAD = { "alice", "bob", "carol", "dave" }
local FLANKS = {
    { x = 3222, z = 3217, level = 0 },
    { x = 3224, z = 3217, level = 0 },
    { x = 3224, z = 3219, level = 0 },
    { x = 3222, z = 3219, level = 0 },
}

return {
    tick = function(api: Api)
        if not api.team.join(SQUAD) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("team missing")
        end

        local bank = api.bank.openNearest()
        if bank.status == "done" then
            api.bank.close()
        end

        local spot = FLANKS[st.role] or FLANKS[1]
        local moved = api.walk.to(spot.x, spot.z, spot.level)
        if moved.failed then
            api.stop("flank move failed")
        end

        local hp = api.stat("Hitpoints")
        api.team.signal("ready", { ready = true, hp = hp and hp.level or 0 }, { scope = "member" })
        if st.isLeader then
            api.team.signal("phase", "engage", { scope = "team", latch = true })
        end
        api.wait()

        local res = api.combat.neural({
            policy = api.settings.str("policy", "pve"),
            maxTicks = 100,
            fleeOutOfPrayer = true,
            fleeHpPct = 20,
        })
        api.log("raid fight", res.outcome, "phase=" .. tostring(api.team.get("phase", "team")))

        if st.isLeader then
            api.team.lead()
        end
        api.team.signal("ready", nil)
        api.wait()
        api.stop("raid cycle finished")
    end,

    onStop = function(reason: string)
        api.team.leave()
        api.log("raid exited:", reason)
    end,
}
