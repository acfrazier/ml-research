--!nonstrict
manifest {
    apiVersion = 2,
    name = "Prayer-Safe Neural Sub-Squad",
    version = "1.0.0",
    author = "274bot",
    description = "Runs locked-weapon neural PvE combat with a prayer ripcord and leader handoff.",
    category = "Combat",
    tags = { "team", "neural-combat", "prayer", "ripcord" },
    settings = {
        maxTicks = { type = "number", default = 90, min = 20, max = 300, label = "Max fight ticks" },
    },
    capabilities = {},
}

local SQUAD = { "alice", "bob", "carol", "dave" }

return {
    tick = function(api: Api)
        if not api.team.join(SQUAD) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("no team state")
        end

        local active = 0
        for _, m in ipairs(st.members) do
            if m.state == "active" then
                active += 1
            end
        end

        local w = api.walk.to(3221 + st.role, 3217, 0)
        if w.failed then
            api.stop("flank approach failed")
        end

        local res = api.combat.neural({
            policy = "pve",
            maxTicks = math.floor(api.settings.num("maxTicks", 90)),
            fleeOutOfPrayer = true,
            lockEquipSwitches = true,
        })

        api.team.signal("fight", { outcome = res.outcome, ticks = res.ticks, active = active }, { scope = "member" })
        api.wait()

        if st.isLeader then
            api.team.lead()
            api.wait()
        end
        api.log("sub-squad fight finished:", res.outcome, "ticks=" .. tostring(res.ticks))
        api.team.signal("fight", nil)
        api.wait()
        api.stop("sub-squad run complete")
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
