--!nonstrict
manifest {
    apiVersion = 2,
    name = "Team Gate-Rope Entry Barrier",
    version = "1.0.0",
    author = "274bot",
    description = "Role 1 opens or ropes the tunnel gate and latches team entry before the squad advances.",
    category = "Team",
    tags = { "team", "gate", "barrier", "locs" },
    settings = {},
    capabilities = {},
}

local ROSTER = { "alice", "bob", "carol", "dave" }
local BEYOND_GATE = { x = 3228, z = 3220, level = 0 }

return {
    tick = function(api: Api)
        if not api.team.join(ROSTER) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("team missing")
        end

        api.team.signal("at_gate", true, { scope = "member" })
        if st.role == 1 then
            local ropes = api.inventory.count("Rope")
            local gates = api.locs({ name = "Gate", radius = 12 })
            if #gates > 0 then
                api.loc.interact(gates[1].tile, "Open")
                api.wait()
            end
            api.team.signal("gate_open", { opened = true, ropesLeft = ropes }, {
                scope = "team",
                latch = true,
            })
            api.wait()
        end

        local leadStage = api.team.get("stage", 1)
        local gateState = api.team.get("gate_open", "team")
        api.log("advancing past gate", "r1=" .. tostring(leadStage), "gate=" .. tostring(gateState ~= nil))

        local w = api.walk.to(BEYOND_GATE.x, BEYOND_GATE.z + st.role - 1, BEYOND_GATE.level)
        api.team.signal("at_gate", nil)
        api.wait()
        api.stop(w.ok and "squad cleared gate" or "gate advance failed")
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
